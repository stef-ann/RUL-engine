"""Validation of the final LSTM on the training data's held-out engines.

Same protocol as tune_lstm.py and the Colab search:
  - train on the 208 training engines;
  - the 52 validation engines are split by engine into "tune" (26, which
    chose the hyperparameters and the epoch) and "holdout" (26, never used
    for any choice);
  - the model is kept at the epoch the search chose (read from the study),
    so the holdout RMSE is an honest estimate.

The tuned setting is trained with five seeds. Every run goes on to
MAX_EPOCHS so the RMSE curves show what happens before and after the chosen
epoch; the weights saved are those at the chosen epoch. The final prediction
is the mean of the five seeds, which is scored on the holdout engines too.

Run (from anywhere):  python LSTM_FINAL/validate_lstm.py
On a CPU this takes about 30 minutes (seeds in parallel); on a GPU, use
validate_lstm_colab.ipynb, which runs this script and the two after it.
Writes models/lstm_seed{N}.pt, results/training_history.csv,
results/holdout_predictions.csv, results/validation_metrics.json.
Then run predict_lstm.py and plot_lstm.py.
"""

import json
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from final_setup import (MAX_EPOCHS, MODELS_DIR, RESULTS_DIR, SEEDS,
                         load_best_config, metrics, split_validation,
                         window_index, load_tables)
from lstm import (FEATURES, RUL_CAP, LSTMRegressor, load_data, make_windows,
                  penalty, rmse)

# On a GPU (e.g. validate_lstm_colab.ipynb) the seeds run one after another;
# on a CPU they run in parallel, a few threads each.
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
THREADS_PER_RUN = 3


def predict(model, X, chunk=8192):
    """RUL predictions in flights (lstm.predict, on DEVICE in chunks)."""
    model.eval()
    with torch.no_grad():
        out = [model(torch.from_numpy(X[i:i + chunk]).to(DEVICE)).cpu().numpy()
               for i in range(0, len(X), chunk)]
    return np.concatenate(out) * RUL_CAP


def run_seed(seed):
    if DEVICE.type == "cpu":
        torch.set_num_threads(THREADS_PER_RUN)
    cfg, _ = load_best_config()
    cfg["seed"] = seed
    w, chosen = cfg["window"], cfg["epochs"]

    train, val, _ = load_data()
    tune, hold = split_validation(val)
    X_tr, y_tr, _ = make_windows(train, w)
    X_tu, y_tu, _ = make_windows(tune, w)
    X_ho, y_ho, _ = make_windows(hold, w)

    # Same training loop as lstm.train_model, with every split scored per epoch.
    torch.manual_seed(seed)
    np.random.seed(seed)
    loader = DataLoader(
        TensorDataset(torch.from_numpy(X_tr), torch.from_numpy(y_tr / RUL_CAP)),
        batch_size=cfg["batch"], shuffle=True)
    model = LSTMRegressor(X_tr.shape[2], cfg["hidden"], cfg["layers"],
                          cfg["dropout"]).to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
    loss_fn = nn.MSELoss()

    history, t0 = [], time.time()
    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        for xb, yb in loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            optimizer.zero_grad()
            loss = loss_fn(model(xb), yb) + penalty(model, cfg["l1"], cfg["l2"])
            loss.backward()
            optimizer.step()
        history.append(dict(seed=seed, epoch=epoch,
                            train=rmse(predict(model, X_tr), y_tr),
                            tune=rmse(predict(model, X_tu), y_tu),
                            holdout=rmse(predict(model, X_ho), y_ho)))
        if epoch == chosen:
            torch.save(model.state_dict(), MODELS_DIR / f"lstm_seed{seed}.pt")
            hold_pred = predict(model, X_ho)
        print(f"seed {seed} epoch {epoch:2d}  train {history[-1]['train']:5.2f}  "
              f"tune {history[-1]['tune']:5.2f}  holdout {history[-1]['holdout']:5.2f}"
              f"  ({time.time() - t0:.0f}s)", flush=True)
    return seed, history, hold_pred


def main():
    MODELS_DIR.mkdir(exist_ok=True)
    RESULTS_DIR.mkdir(exist_ok=True)
    cfg, info = load_best_config()
    print(f"best of {info['n_trials']} Colab trials: trial {info['trial']}, "
          f"tune RMSE {info['tune_rmse']:.2f} at epoch {cfg['epochs']}")
    print({k: (round(v, 6) if isinstance(v, float) else v) for k, v in cfg.items()})
    print(f"features: {FEATURES}\ndevice: {DEVICE}")
    if DEVICE.type == "cuda":
        print(f"training seeds {SEEDS} one after another on the GPU ...\n", flush=True)
        results = [run_seed(seed) for seed in SEEDS]
    else:
        print(f"training seeds {SEEDS} in parallel on the CPU ...\n", flush=True)
        with ProcessPoolExecutor(max_workers=len(SEEDS)) as pool:
            results = list(pool.map(run_seed, SEEDS))

    history = pd.DataFrame([h for _, hist, _ in results for h in hist])
    history.to_csv(RESULTS_DIR / "training_history.csv", index=False)

    _, val, _ = load_tables()
    _, hold = split_validation(val)
    table = window_index(hold)
    for seed, _, pred in results:
        table[f"pred_seed{seed}"] = pred
    seed_cols = [f"pred_seed{s}" for s in SEEDS]
    table["RUL_pred"] = table[seed_cols].mean(axis=1)
    table["pred_std"] = table[seed_cols].std(axis=1)
    table.round(2).to_csv(RESULTS_DIR / "holdout_predictions.csv", index=False)

    last = table.groupby("EngineID").tail(1)
    summary = {}
    for name in seed_cols + ["RUL_pred"]:
        key = "ensemble" if name == "RUL_pred" else name.replace("pred_", "")
        summary[key] = dict(all_windows=metrics(table[name], table["RUL_true"]),
                            last_flight=metrics(last[name], last["RUL_true"]))
    single = [summary[f"seed{s}"]["all_windows"]["rmse"] for s in SEEDS]

    out = dict(config=cfg, search=info, seeds=SEEDS, max_epochs=MAX_EPOCHS,
               holdout_engines=int(hold["EngineID"].nunique()),
               holdout_windows=len(table), metrics=summary,
               single_seed_rmse_mean=float(np.mean(single)),
               single_seed_rmse_std=float(np.std(single, ddof=1)))
    (RESULTS_DIR / "validation_metrics.json").write_text(json.dumps(out, indent=2))

    print(f"\nholdout engines: {out['holdout_engines']}, windows: {len(table)}")
    print(f"{'model':10s} {'RMSE':>6s} {'MAE':>6s} {'bias':>6s}   last flight RMSE")
    for key, m in summary.items():
        a, l = m["all_windows"], m["last_flight"]
        print(f"{key:10s} {a['rmse']:6.2f} {a['mae']:6.2f} {a['bias']:+6.2f}   {l['rmse']:6.2f}")
    print(f"single seeds: RMSE {np.mean(single):.2f} +/- {np.std(single, ddof=1):.2f}")


if __name__ == "__main__":
    main()

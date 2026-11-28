"""Bayesian hyperparameter search for the Bi-cLSTM in bi_clstm.py, using Optuna.

Same protocol as model_LSTM/tune_lstm.py, so the two models are compared
fairly:
  - TPE sampler proposes settings; a median pruner stops weak trials early.
  - The 52 validation engines are split in half by engine (alternate IDs):
      "tune" engines score every trial and drive early stopping,
      "holdout" engines are scored once, for the best setting only.
  - The test engines are only used for the final predictions.

The paper picked its number of blocks on the test scores it then reported;
here every choice is made on the tune engines, and the holdout RMSE is the
honest estimate.

Run (from anywhere):  python model_BiCLSTM/tune_bi_clstm.py --inputs paper
                      python model_BiCLSTM/tune_bi_clstm.py --inputs ours --trials 50
Each input set has its own study in model_BiCLSTM/optuna_bi_clstm.db, so a
rerun continues where it stopped.
"""

import argparse

import optuna
import pandas as pd

from bi_clstm import (HERE, DEFAULTS, load_data, make_windows, predict, rmse,
                      train_model)

MAX_EPOCHS = 60

parser = argparse.ArgumentParser()
parser.add_argument("--inputs", choices=["paper", "ours"], default="paper")
parser.add_argument("--trials", type=int, default=30)
parser.add_argument("--timeout", type=int, default=None, help="seconds")
args = parser.parse_args()

train, val, test, features = load_data(args.inputs)
val_ids = sorted(val["EngineID"].unique())
tune_ids, hold_ids = val_ids[0::2], val_ids[1::2]     # alternate engines
val_tune = val[val["EngineID"].isin(tune_ids)]
val_hold = val[val["EngineID"].isin(hold_ids)]

_windows = {}


def windows(w):
    """Windowed arrays for a given window length, built once and cached."""
    if w not in _windows:
        _windows[w] = (make_windows(train, features, w),
                       make_windows(val_tune, features, w))
    return _windows[w]


def objective(trial):
    cfg = dict(DEFAULTS, inputs=args.inputs, epochs=MAX_EPOCHS)
    cfg.update(
        window=trial.suggest_int("window", 10, 40, step=5),
        blocks=trial.suggest_int("blocks", 1, 6),
        proj=trial.suggest_int("proj", 16, 128, log=True),
        hidden=trial.suggest_int("hidden", 16, 128, log=True),
        corr=trial.suggest_int("corr", 16, 128, log=True),
        dropout=trial.suggest_float("dropout", 0.0, 0.5),
        lr=trial.suggest_float("lr", 1e-4, 1e-2, log=True),
        batch=trial.suggest_categorical("batch", [128, 256, 512]),
        l2=trial.suggest_float("l2", 1e-9, 1e-3, log=True),
    )
    (X_tr, y_tr, _), (X_va, y_va, _) = windows(cfg["window"])

    def on_epoch(epoch, val_rmse):
        trial.report(val_rmse, epoch)
        if trial.should_prune():
            raise optuna.TrialPruned()

    _, history = train_model(cfg, X_tr, y_tr, X_va, y_va, on_epoch=on_epoch)
    best_epoch = min(range(len(history)), key=history.__getitem__) + 1
    trial.set_user_attr("best_epoch", best_epoch)
    return history[best_epoch - 1]


study = optuna.create_study(
    study_name=f"bi_clstm_{args.inputs}",
    storage=f"sqlite:///{(HERE / 'optuna_bi_clstm.db').as_posix()}",
    load_if_exists=True,
    direction="minimize",
    sampler=optuna.samplers.TPESampler(seed=0),
    pruner=optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=5),
)
study.optimize(objective, n_trials=args.trials, timeout=args.timeout)

# ---------------------------------------------------------------- report
done = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
pruned = [t for t in study.trials if t.state == optuna.trial.TrialState.PRUNED]
print(f"\n{len(done)} trials completed, {len(pruned)} pruned")

best = study.best_trial
print(f"best tune-engine RMSE {best.value:.2f} (trial {best.number}, "
      f"epoch {best.user_attrs['best_epoch']})")
for k, v in best.params.items():
    print(f"  {k:8s} {v:.3g}" if isinstance(v, float) else f"  {k:8s} {v}")

# Refit the best setting with early stopping on the tune engines (as during
# the search), then score the holdout engines once.
cfg = dict(DEFAULTS, inputs=args.inputs, epochs=MAX_EPOCHS, **best.params)
(X_tr, y_tr, _), (X_va, y_va, _) = windows(cfg["window"])
model, _ = train_model(cfg, X_tr, y_tr, X_va, y_va)

X_ho, y_ho, _ = make_windows(val_hold, features, cfg["window"])
X_ho_last, y_ho_last, _ = make_windows(val_hold, features, cfg["window"],
                                       last_only=True)
print(f"\nholdout RMSE, all windows      : {rmse(predict(model, X_ho), y_ho):.2f}")
print(f"holdout RMSE, last flight only : "
      f"{rmse(predict(model, X_ho_last), y_ho_last):.2f}")

X_te, _, te_ids = make_windows(test, features, cfg["window"],
                               with_target=False, last_only=True)
out = HERE / f"bi_clstm_tuned_{args.inputs}_test_predictions.csv"
pd.DataFrame({"EngineID": te_ids, "RUL_pred": predict(model, X_te).round(1)}) \
    .to_csv(out, index=False)
print("test predictions saved to", out)

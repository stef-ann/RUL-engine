"""Bayesian hyperparameter search for the convolutional Bi-LSTM, using Optuna.

Same protocol as model_LSTM/tune_lstm.py and model_BiCLSTM/tune_bi_clstm.py:
TPE sampler, median pruner, the 52 validation engines split by engine into
"tune" (scores every trial, drives early stopping) and "holdout" (scored once,
for the best setting). Searches the settings the paper does not give
(window, kernel) and the ones it fixed by hand (dropout, learning rate,
batch, L1 / L2), keeping its layer sizes. Patience is fixed at 10 epochs.

Run (from anywhere):  python model_ConvBiLSTM/tune_conv_bilstm.py --trials 30
Results are stored in model_ConvBiLSTM/optuna_conv_bilstm.db.
"""

import argparse

import optuna
import pandas as pd

from conv_bilstm import (HERE, DEFAULTS, load_data, make_windows, predict,
                         rmse, train_model)

MAX_EPOCHS = 100

parser = argparse.ArgumentParser()
parser.add_argument("--trials", type=int, default=30)
parser.add_argument("--timeout", type=int, default=None, help="seconds")
args = parser.parse_args()

train, val, test, features = load_data()
val_ids = sorted(val["EngineID"].unique())
tune_ids, hold_ids = val_ids[0::2], val_ids[1::2]
val_tune = val[val["EngineID"].isin(tune_ids)]
val_hold = val[val["EngineID"].isin(hold_ids)]

_windows = {}


def windows(w):
    if w not in _windows:
        _windows[w] = (make_windows(train, features, w),
                       make_windows(val_tune, features, w))
    return _windows[w]


def objective(trial):
    cfg = dict(DEFAULTS, epochs=MAX_EPOCHS, patience=10)
    cfg.update(
        window=trial.suggest_int("window", 15, 50, step=5),
        kernel=trial.suggest_categorical("kernel", [3, 5, 7]),
        dropout=trial.suggest_float("dropout", 0.1, 0.6),
        lr=trial.suggest_float("lr", 1e-4, 3e-3, log=True),
        batch=trial.suggest_categorical("batch", [128, 200, 256, 512]),
        l1=trial.suggest_float("l1", 1e-10, 1e-5, log=True),
        l2=trial.suggest_float("l2", 1e-10, 1e-4, log=True),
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
    study_name="conv_bilstm",
    storage=f"sqlite:///{(HERE / 'optuna_conv_bilstm.db').as_posix()}",
    load_if_exists=True,
    direction="minimize",
    sampler=optuna.samplers.TPESampler(seed=0),
    pruner=optuna.pruners.MedianPruner(n_startup_trials=5, n_warmup_steps=5),
)
study.optimize(objective, n_trials=args.trials, timeout=args.timeout)

done = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
pruned = [t for t in study.trials if t.state == optuna.trial.TrialState.PRUNED]
print(f"\n{len(done)} trials completed, {len(pruned)} pruned")
best = study.best_trial
print(f"best tune-engine RMSE {best.value:.2f} (trial {best.number}, "
      f"epoch {best.user_attrs['best_epoch']})")
for k, v in best.params.items():
    print(f"  {k:8s} {v:.3g}" if isinstance(v, float) else f"  {k:8s} {v}")

cfg = dict(DEFAULTS, epochs=MAX_EPOCHS, patience=10, **best.params)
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
out = HERE / "conv_bilstm_tuned_test_predictions.csv"
pd.DataFrame({"EngineID": te_ids, "RUL_pred": predict(model, X_te).round(1)}) \
    .to_csv(out, index=False)
print("test predictions saved to", out)

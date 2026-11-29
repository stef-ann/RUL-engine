"""Shared settings for the final LSTM: the tuned configuration, seeds, the
validation split, folders and metrics.

The configuration is read from the Colab Optuna study in
colab_results/optuna_lstm.db (50 trials), so it is never typed by hand:
its best trial's hyperparameters, and the epoch at which that trial scored
best on the tune engines. That epoch is fixed before any holdout engine is
looked at.
"""

from pathlib import Path

import numpy as np
import optuna

from lstm import DEFAULTS, RUL_CAP

HERE = Path(__file__).resolve().parent          # LSTM_FINAL/
STUDY_DB = HERE / "colab_results" / "optuna_lstm.db"
STUDY_NAME = "lstm_rul"
MODELS_DIR = HERE / "models"                    # trained weights, one file per seed
RESULTS_DIR = HERE / "results"                  # CSV / JSON outputs
FIG_DIR = HERE / "figures"                      # presentation graphics

SEEDS = [0, 1, 2, 3, 4]   # five independent trainings; predictions are averaged
MAX_EPOCHS = 30           # as in the search, so the curves show the whole run


def load_best_config():
    """Hyperparameters of the best Optuna trial, plus the epoch it was scored at."""
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.load_study(study_name=STUDY_NAME,
                              storage=f"sqlite:///{STUDY_DB.as_posix()}")
    best = study.best_trial
    cfg = dict(DEFAULTS, **best.params, epochs=best.user_attrs["best_epoch"])
    info = dict(trial=best.number, tune_rmse=best.value,
                n_trials=len(study.trials))
    return cfg, info


def split_validation(val):
    """Same split as tune_lstm.py: alternate validation engines go to
    tune (chose the hyperparameters and the epoch) / holdout (never used for
    any choice, so its RMSE is an honest estimate)."""
    ids = sorted(val["EngineID"].unique())
    tune_ids, hold_ids = ids[0::2], ids[1::2]
    return (val[val["EngineID"].isin(tune_ids)],
            val[val["EngineID"].isin(hold_ids)])


def window_index(df, last_only=False):
    """EngineID, Cycle and capped RUL for each window, in the same order as
    lstm.make_windows, so predictions can be matched to flights."""
    cols = ["EngineID", "Cycle"] + (["RUL"] if "RUL" in df else [])
    out = df[cols].sort_values(["EngineID", "Cycle"], kind="stable")
    if last_only:
        out = out.groupby("EngineID").tail(1)
    out = out.reset_index(drop=True)
    if "RUL" in out:
        out["RUL_true"] = np.minimum(out.pop("RUL"), RUL_CAP)
    return out


def metrics(pred, true):
    """RMSE, MAE and bias (mean of predicted - true; positive = predicts too
    much remaining life, the dangerous direction)."""
    err = np.asarray(pred) - np.asarray(true)
    return dict(rmse=float(np.sqrt(np.mean(err ** 2))),
                mae=float(np.mean(np.abs(err))),
                bias=float(np.mean(err)))

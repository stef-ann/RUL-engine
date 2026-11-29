"""Test-engine predictions from the validated LSTM.

Loads the five seed models saved by validate_lstm.py (the exact models the
holdout RMSE describes) and predicts every test engine's RUL at its last
observed flight. The prediction is the mean of the five seeds; their spread
(standard deviation, min, max) is a rough measure of how sure the model is.

It also predicts RUL at every observed flight of every test engine, which the
plots use to check that predictions fall steadily as an engine ages.

The test engines' true RULs (GroundTruth/) are not used here.

Run (from anywhere):  python LSTM_FINAL/predict_lstm.py     # after validate_lstm.py
Writes results/test_predictions.csv and results/test_trajectories.csv.
"""

import numpy as np
import pandas as pd
import torch

from final_setup import (MODELS_DIR, RESULTS_DIR, SEEDS, load_best_config,
                         window_index, load_tables)
from lstm import FEATURES, LSTMRegressor, make_windows, predict


def load_models(cfg):
    models = []
    for seed in SEEDS:
        path = MODELS_DIR / f"lstm_seed{seed}.pt"
        if not path.exists():
            raise SystemExit(f"{path} not found: run validate_lstm.py first")
        model = LSTMRegressor(len(FEATURES), cfg["hidden"], cfg["layers"], cfg["dropout"])
        model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
        models.append(model)
    return models


def main():
    cfg, _ = load_best_config()
    models = load_models(cfg)
    _, _, test = load_tables()
    w = cfg["window"]

    # Last observed flight of each test engine: the prediction to report.
    X_last, _, _ = make_windows(test, w, with_target=False, last_only=True)
    last = window_index(test, last_only=True).rename(columns={"Cycle": "flights_observed"})
    preds = np.column_stack([predict(m, X_last) for m in models])
    for seed, col in zip(SEEDS, preds.T):
        last[f"pred_seed{seed}"] = col
    last["RUL_pred"] = preds.mean(axis=1)
    last["RUL_std"] = preds.std(axis=1, ddof=1)
    last["RUL_min"], last["RUL_max"] = preds.min(axis=1), preds.max(axis=1)
    cols = ["EngineID", "flights_observed", "RUL_pred", "RUL_std", "RUL_min", "RUL_max"]
    last = last[cols + [f"pred_seed{s}" for s in SEEDS]].round(1)
    last.to_csv(RESULTS_DIR / "test_predictions.csv", index=False)

    # Every observed flight (from flight 20, where the feature tables start).
    X_all, _, _ = make_windows(test, w, with_target=False)
    traj = window_index(test)
    traj["RUL_pred"] = np.mean([predict(m, X_all) for m in models], axis=0).round(1)
    traj.to_csv(RESULTS_DIR / "test_trajectories.csv", index=False)

    print(f"{len(last)} test engines, {len(models)} seed models, window {w}")
    print(last[cols].describe().round(1).to_string())
    print("\nsaved results/test_predictions.csv and results/test_trajectories.csv")


if __name__ == "__main__":
    main()

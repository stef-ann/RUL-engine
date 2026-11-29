# Final LSTM model

The RUL model chosen for this project: a two-layer LSTM on the feature vector from [`features.ipynb`](../features.ipynb), which is six regime-normalized sensors, the three PCA health-indicator features and the flight number. Its settings come from a 50-trial Bayesian search on Colab, and it is validated on engines that played no part in choosing them.

**[`LSTM_FINAL_guide.pdf`](LSTM_FINAL_guide.pdf)** explains the model, the validation and the scripts with flow charts, and shows the results.

## Results

Produced by the Colab run (see below): the holdout RMSE, MAE and bias for each seed and for their mean are in `results/validation_metrics.json`, and page 1 of the guide summarizes them.

## Files

| File | Contents |
|---|---|
| [`lstm.py`](lstm.py) | Data loading, windowing, the LSTM and its training loop |
| [`tune_lstm.py`](tune_lstm.py), [`tune_lstm_colab.ipynb`](tune_lstm_colab.ipynb) | The Optuna search, locally or on a Colab GPU |
| `colab_results/` | The Colab search: `optuna_lstm.db` (50 trials) and its test predictions |
| `colab_figures/` | Search history and hyperparameter importance ([`plot_colab_results.py`](colab_figures/plot_colab_results.py)) |
| [`final_setup.py`](final_setup.py) | Shared settings: reads the best configuration from the study; seeds, validation split, metrics |
| [`validate_lstm.py`](validate_lstm.py) | Trains the final setting with 5 seeds and scores the holdout engines |
| [`predict_lstm.py`](predict_lstm.py) | Test-engine predictions from the 5 validated models |
| [`plot_lstm.py`](plot_lstm.py) | Presentation figures in `figures/` |
| [`make_guide.py`](make_guide.py) | Builds `LSTM_FINAL_guide.pdf` |
| [`validate_lstm_colab.ipynb`](validate_lstm_colab.ipynb) | Runs validation, prediction, plotting and the guide on a Colab GPU |
| `models/` | Trained weights, one file per seed |
| `results/` | Training history, holdout and test predictions, metrics |
| `figures/` | The figures below |

## How to run

### On a Colab GPU (recommended)

The validation is the only slow step. [`validate_lstm_colab.ipynb`](validate_lstm_colab.ipynb) runs it, then the prediction, plotting and guide scripts, on a Colab GPU, unchanged:

1. Commit and push `LSTM_FINAL/` to a GitHub branch, and set `BRANCH` in the notebook to it.
2. In Colab (browser or VS Code's Colab extension): *Runtime → Change runtime type → GPU*, then *Run all*.
3. It prints the results into the notebook and downloads `lstm_final_results.zip`, which holds `models/`, `results/`, `figures/` and the rebuilt `LSTM_FINAL_guide.pdf`. Unzip it into `LSTM_FINAL/`.

### Locally

From the repository root:

```bash
python LSTM_FINAL/validate_lstm.py     # about 30 min on a CPU (5 seeds in parallel)
python LSTM_FINAL/predict_lstm.py      # seconds
python LSTM_FINAL/plot_lstm.py         # seconds
python LSTM_FINAL/make_guide.py        # seconds; works before validation too, without results
```

They read the feature tables in `../Features/`, written by `features.ipynb`, and the search results in `colab_results/optuna_lstm.db`.

To search the settings again, run [`tune_lstm_colab.ipynb`](tune_lstm_colab.ipynb), put its `optuna_lstm.db` in `colab_results/`, then rerun the validation. Every script reads the best configuration from that database, so nothing is typed by hand.

## Validation protocol

The 260 training engines are split by engine: 208 to train on and 52 for validation. The 52 are halved again:

| Engines | Used for |
|---|---|
| 208 train | Training |
| 26 tune | Scoring every search trial and choosing the epoch |
| 26 holdout | Nothing until the end; scored once |

The search chose the settings and the stopping epoch on the tune engines. `validate_lstm.py` then trains that setting with 5 seeds, keeps each seed's weights at the chosen epoch and scores the holdout engines. It also scores every epoch up to 30, but only to draw the RMSE curves: nothing is chosen from them. The reported prediction is the mean of the 5 seeds.

The test engines' true RULs (`GroundTruth/`) are not used.

## Figures

`plot_lstm.py` writes these to `figures/`:

| Figure | Shows |
|---|---|
| `01_rmse_per_epoch.png` | Train, tune and holdout RMSE after each epoch (mean of 5 seeds, min–max band), with the chosen epoch marked |
| `02_holdout_rmse_by_seed.png` | Holdout RMSE of each seed and of their mean |
| `03_holdout_predicted_vs_true.png` | Every holdout flight: predicted vs true RUL |
| `04_holdout_engines.png` | Predicted and true RUL over life for six holdout engines, shortest to longest |
| `05_holdout_error_by_rul.png` | Error distribution by true remaining life |
| `06_test_predictions.png` | Test engines: predicted RUL at the last observed flight, with seed spread, and its distribution |
| `07_test_trajectories.png` | Predicted RUL at every observed flight of every test engine |
| `08_test_health_vs_predicted.png` | Health indicator against predicted RUL on the test engines |

The Optuna search figures (history, hyperparameter importance) are in `colab_figures/`.

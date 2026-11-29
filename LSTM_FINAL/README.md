# Final LSTM model

The RUL model chosen for this project: a two-layer LSTM on the feature vector from [`features.ipynb`](../features.ipynb), which is six regime-normalized sensors, the three PCA health-indicator features and the flight number. Its settings come from a 50-trial Bayesian search on Colab, and it is validated on engines that played no part in choosing them.

**[`LSTM_FINAL_guide.pdf`](LSTM_FINAL_guide.pdf)** explains the model, the validation and the scripts with flow charts, and shows the results.

## Results

RESULTS_TABLE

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
| [`validate_lstm_colab.ipynb`](validate_lstm_colab.ipynb) | Runs validation, prediction and plotting on a Colab GPU |
| `models/` | Trained weights, one file per seed |
| `results/` | Training history, holdout and test predictions, metrics |
| `figures/` | The figures below |

## How to run

From the repository root:

```bash
python LSTM_FINAL/validate_lstm.py     # about 30 min on a CPU (5 seeds in parallel)
python LSTM_FINAL/predict_lstm.py      # seconds
python LSTM_FINAL/plot_lstm.py         # seconds
python LSTM_FINAL/make_guide.py        # seconds
```

They read the feature tables in `../Features/`, written by `features.ipynb`, and the search results in `colab_results/optuna_lstm.db`.

### On a Colab GPU

The validation is the only slow step. [`validate_lstm_colab.ipynb`](validate_lstm_colab.ipynb) runs it and the two scripts after it on a Colab GPU, unchanged:

1. Commit and push `LSTM_FINAL/` to a GitHub branch, and set `BRANCH` in the notebook to it.
2. In Colab (browser or VS Code's Colab extension): *Runtime → Change runtime type → GPU*, then *Run all*.
3. It prints the results into the notebook and downloads `lstm_final_results.zip`. Unzip it into `LSTM_FINAL/`, then run `make_guide.py` locally to rebuild the PDF.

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

FIGURE_LIST

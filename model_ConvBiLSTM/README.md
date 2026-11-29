# Deep-stacked convolutional Bi-LSTM

Re-implementation of C. W. Hong, C. Lee, K. Lee, M.-S. Ko, D. E. Kim, K. Hur, "Remaining Useful Life Prognosis for Turbofan Engine Using Explainable Deep Neural Networks with Dimensionality Reduction", [Sensors 2020, 20(22), 6626](https://www.mdpi.com/1424-8220/20/22/6626), on our data. The paper reports RMSE 10.41 on C-MAPSS FD001 (one operating condition).

## Files

| File | Contents |
|---|---|
| [`preprocess.py`](preprocess.py) | The paper's preprocessing, adapted to six regimes, plus our PCA health indicator; writes `features/` |
| [`conv_bilstm.py`](conv_bilstm.py) | Model, training with early stopping, test predictions |
| [`tune_conv_bilstm.py`](tune_conv_bilstm.py) | Optuna search, same protocol as `LSTM_FINAL/tune_lstm.py` |
| [`../rul_common.py`](../rul_common.py) | Raw data loading, the 208 / 52 engine split, and the PCA health indicator, shared with `model_BiCLSTM/` |

## How to run

```bash
python model_ConvBiLSTM/preprocess.py
python model_ConvBiLSTM/conv_bilstm.py
python model_ConvBiLSTM/tune_conv_bilstm.py --trials 30
```

The network has 1.37 million parameters and takes about 1.7 minutes per epoch on a CPU. With the paper's learning rate of 10⁻⁴ it needs many epochs, so run it on a GPU, which is used automatically when present.

### On Colab (GPU)

[`conv_bilstm_colab.ipynb`](conv_bilstm_colab.ipynb) does the same as the three commands above on a Colab GPU. Open it in Colab, choose *Runtime → Change runtime type → GPU*, then *Runtime → Run all*. It clones the repo branch named in `BRANCH` and runs `preprocess.py` there, so push that branch first. Otherwise it asks you to upload the four files in `features/`. Switches in its Settings cell:

| Setting | What it does |
|---|---|
| `RUN_DEFAULTS` | One run with the paper's settings, as `conv_bilstm.py` |
| `RUN_SEARCH` | The Optuna search, as `tune_conv_bilstm.py`, then the holdout RMSE |
| `USE_AMP` | Mixed precision on the GPU, for speed; turn it off if the losses turn NaN |
| `USE_DRIVE` | Keep the Optuna database in Google Drive between sessions |

At the end it prints the test predictions and the Optuna trial table into the notebook's output, so they are saved with the notebook. In Colab in the browser, it also downloads the predictions and the Optuna database. From VS Code the kernel runs on Colab's machine, so files it writes stay there; save the notebook and the printed results come with it.

## Preprocessing

| Step | Paper (FD001) | Here (six regimes) |
|---|---|---|
| Scaling | Min-max to [0, 1], global | Min-max to [0, 1] **within each regime**, fitted on training engines. Global scaling would mostly encode the regime. |
| Sensor selection | Drop sensors with \|Pearson r\| with RUL below 30% (its best variant) | Same threshold on the regime-scaled sensors; keeps 13 sensors and drops NRc, P15, farB, epr and the four that are constant within regimes. `--corr` changes the threshold. |
| Health indicator | – | **Added:** `health`, `health_delta`, `health_slope` (PCA HI), always kept, min-max scaled on training engines |
| Window | Not stated | 30 flights by default, searched 15–50 by the tuner |
| Target | Cap not stated | RUL capped at 125, as in our other models |
| Validation | 5% of training data | Our 208 / 52 split by engine, the same as every other model here |

That gives 16 inputs per flight. `preprocess.py --no-hi` drops the health indicator.

## Model (Fig. 3 and Table 3 of the paper)

```
input (window x F)
1D CNN 128 -> dropout -> 1D CNN 64 -> dropout -> 1D CNN F  + input          -> dropout
LSTM 128   -> dropout -> LSTM 64   -> dropout -> LSTM F    + CNN block output -> dropout
Bi-LSTM (256 out) -> dropout -> Bi-LSTM (512 out) -> dense -> RUL
```

The third CNN and LSTM layers have as many units as there are input features (Table 3 lists 22 / 15 / 14 / 13 for its four sensor sets), which is what lets each residual connection add a block's input to its output.

From the paper: ReLU, dropout 0.55, RMSE loss, Adam with learning rate 10⁻⁴, mini-batches of 200, up to 200 epochs with early stopping, and optional LASSO / ridge / elastic-net penalties (`--l1`, `--l2`, or both).

Chosen here because the paper does not give them:
- window length (30);
- convolution kernel size (3, with padding that keeps the window length so the residuals line up);
- early-stopping patience (15 epochs);
- Bi-LSTM sizes: Table 3's "256–512" is read as the layers' outputs, so 128 and 256 units per direction.

## Not implemented

The paper's SHAP explanations (DeepExplainer force, decision and summary plots). They need the `shap` package, which is not installed here.

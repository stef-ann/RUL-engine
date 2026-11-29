# Bi-cLSTM: residual-corrected bidirectional LSTM

Re-implementation of R. H. Chowdhury, N. Daiyan, F. Ahmed, M. R. Iqbal, M. Sheikh, "Bi-cLSTM: Residual-Corrected Bidirectional LSTM for Aero-Engine RUL Estimation", [arXiv 2603.00745](https://arxiv.org/abs/2603.00745), 2026, on our data. The paper reports RMSE 13.96 on C-MAPSS FD002, which has the same 260 training engines and six operating conditions as our training set.

## Files

| File | Contents |
|---|---|
| [`preprocess.py`](preprocess.py) | The paper's preprocessing plus our PCA health indicator; writes `features/` |
| [`bi_clstm.py`](bi_clstm.py) | Model, training with early stopping, test predictions |
| [`tune_bi_clstm.py`](tune_bi_clstm.py) | Optuna search, same protocol as `LSTM_FINAL/tune_lstm.py` |
| [`../rul_common.py`](../rul_common.py) | Raw data loading, the 208 / 52 engine split, and the PCA health indicator, shared with `model_ConvBiLSTM/` |

## How to run

```bash
python model_BiCLSTM/preprocess.py
python model_BiCLSTM/bi_clstm.py
python model_BiCLSTM/tune_bi_clstm.py --inputs paper --trials 30
```

`--inputs ours` trains the same network on the feature tables from `features.ipynb` instead, which separates the effect of the architecture from that of the preprocessing. On a CPU one epoch takes about 20 s with the paper's inputs and 45 s with ours at a 40-flight window. A GPU (Colab) is used automatically when present.

## Preprocessing (`--inputs paper`)

| Step | Paper | Here |
|---|---|---|
| Regimes | K-means (k = 6) on the 3 operating settings | Same, fitted on training engines; it recovers the data's regime labels exactly (adjusted Rand index 1.000) |
| Sensor normalization | Z-score within each regime | Same, fleet-wide statistics per regime |
| Operating settings | Standardized globally, kept as inputs | Same |
| Sensor selection | Random Forest importance ≥ 10⁻³ | Same; keeps 16 sensors, drops T2, P2, farB, Nf_dmd, PCNfR_dmd |
| Smoothing | EWMA, β = 0.98, raw and smoothed both kept | Same, per engine, causal |
| Health indicator | – | **Added:** `health`, `health_delta`, `health_slope` (PCA HI) |
| Window | 15 flights | 15 by default, searched 10–40 by the tuner |
| Target | RUL capped at 125; flights 1–10 not used as targets | Same |
| Validation | 80 / 20 split, method not stated | Our 208 / 52 split by engine, the same as every other model here |

That gives 41 inputs per flight: 19 raw, 19 smoothed and 3 health-indicator features. `preprocess.py --no-hi` drops the health indicator to run the paper's inputs alone.

The PCA health indicator comes from `rul_common.py`. From flight 20 on it is identical to `features.ipynb` (checked on every training flight). Before flight 20 it uses the flights available so far, so every flight has a value and nothing uses future flights.

## Model

```
flights x features -> Linear + ReLU (proj)
  -> [ BiLSTM -> + Corrector(h, x) -> LayerNorm ] x blocks
  -> concatenate each block's window summary -> Linear -> RUL
```

The Corrector is a small feedforward network on each flight's LSTM output and the block's input; its output is added back to the LSTM output (a residual correction). A block's summary is its forward state at the last flight and its backward state at the first flight, so both directions have read the whole window. Both directions only read flights inside the window, which have already happened, so the model does not see the future.

The paper gives the structure but not the sizes. Defaults here: 4 blocks (the paper's choice), 64 projection units, 64 LSTM units per direction, 64 Corrector units, learning rate 10⁻³, batch 256, MSE loss, Adam, early stopping after 10 epochs without improvement. Optional dropout and L1 / L2, as in `LSTM_FINAL/lstm.py`, default to off.

## Differences from the paper worth knowing

- **Honest validation.** The paper chose its number of blocks on the same test scores it reported. Here every choice is made on the tune half of the validation engines and the holdout half is scored once.
- **Test set.** The paper's 13.96 is on FD002's official 259 test engines; ours are a different 100 engines, so the numbers compare only approximately.

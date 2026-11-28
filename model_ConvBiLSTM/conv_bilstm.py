"""Deep-stacked convolutional Bi-LSTM for RUL prediction.

Implements the model of Hong et al., Sensors 2020, 20(22), 6626 (Fig. 3 and
Table 3), on the features from preprocess.py:

    input (window x F)
    1D CNN 128 -> dropout -> 1D CNN 64 -> dropout -> 1D CNN F
        + residual from the input -> dropout
    LSTM 128 -> dropout -> LSTM 64 -> dropout -> LSTM F
        + residual from the CNN block -> dropout
    Bi-LSTM 256 -> dropout -> Bi-LSTM 512 -> dense -> RUL

The third CNN and LSTM layers have as many units as there are input features
(Table 3 lists 22 / 15 / 14 / 13 for its four sensor sets), which is what
lets the residual connections add the block's input to its output.

From the paper: ReLU, dropout 0.55, RMSE loss, Adam with learning rate 1e-4,
mini-batches of 200, up to 200 epochs with early stopping, optional L1 / L2 /
elastic-net penalties. Not given in the paper, so chosen here and searched
by tune_conv_bilstm.py: window length, convolution kernel size (with 'same'
padding so the residual lengths match), early-stopping patience, and whether
"256-512" means outputs or units per direction (read here as outputs: 128 and
256 units per direction).

Run (from anywhere):  python model_ConvBiLSTM/preprocess.py     # once
                      python model_ConvBiLSTM/conv_bilstm.py
Predictions are written to model_ConvBiLSTM/conv_bilstm_test_predictions.csv.
"""

import argparse
import copy
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

HERE = Path(__file__).resolve().parent              # model_ConvBiLSTM/
FEATURE_DIR = HERE / "features"                     # written by preprocess.py
RUL_CAP = 125
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

DEFAULTS = dict(
    window=30,      # not given in the paper
    kernel=3,       # not given in the paper
    conv1=128, conv2=64,          # Table 3
    lstm1=128, lstm2=64,          # Table 3
    bi1=128, bi2=256,             # per direction: Bi-LSTM outputs 256 and 512
    dropout=0.55,   # Table 3
    lr=1e-4,        # Table 3
    batch=200,      # Table 3
    epochs=200,     # Table 3 (maximum)
    patience=15,    # not given in the paper
    l1=0.0,         # Section 4.2: LASSO / ridge / elastic net (both > 0)
    l2=0.0,
    seed=0,
)


# ---------------------------------------------------------------- data
def load_data():
    names = (FEATURE_DIR / "feature_names.txt").read_text().split()
    tables = [pd.read_csv(FEATURE_DIR / f"{s}.csv") for s in ("train", "val", "test")]
    return (*tables, names)


def make_windows(df, features, window, with_target=True, last_only=False):
    """One window ending at every flight of every engine, left-padded by
    repeating the first row so short engines still fill a window."""
    X, y, ids = [], [], []
    for eid, g in df.groupby("EngineID", sort=True):
        g = g.sort_values("Cycle")
        feats = g[features].to_numpy(np.float32)
        feats = np.vstack([np.repeat(feats[:1], window - 1, axis=0), feats])
        rows = [len(g) - 1] if last_only else range(len(g))
        for r in rows:
            X.append(feats[r:r + window])
            ids.append(eid)
        if with_target:
            y.extend(np.minimum(g["RUL"].to_numpy(np.float32), RUL_CAP)[list(rows)])
    X = np.stack(X)
    y = np.array(y, np.float32) if with_target else None
    return X, y, np.array(ids)


# ---------------------------------------------------------------- model
class ConvBiLSTM(nn.Module):
    def __init__(self, n_features, cfg):
        super().__init__()
        k, p = cfg["kernel"], cfg["dropout"]
        pad = k // 2
        self.conv = nn.ModuleList([
            nn.Conv1d(n_features, cfg["conv1"], k, padding=pad),
            nn.Conv1d(cfg["conv1"], cfg["conv2"], k, padding=pad),
            nn.Conv1d(cfg["conv2"], n_features, k, padding=pad),
        ])
        self.lstm = nn.ModuleList([
            nn.LSTM(n_features, cfg["lstm1"], batch_first=True),
            nn.LSTM(cfg["lstm1"], cfg["lstm2"], batch_first=True),
            nn.LSTM(cfg["lstm2"], n_features, batch_first=True),
        ])
        self.bi1 = nn.LSTM(n_features, cfg["bi1"], batch_first=True, bidirectional=True)
        self.bi2 = nn.LSTM(2 * cfg["bi1"], cfg["bi2"], batch_first=True,
                           bidirectional=True)
        self.drop = nn.Dropout(p)
        self.act = nn.ReLU()
        self.head = nn.Linear(2 * cfg["bi2"], 1)
        self.bi2_units = cfg["bi2"]
        if k % 2 == 0:
            raise ValueError("kernel must be odd so 'same' padding keeps the length")

    def forward(self, x):                      # x: (batch, window, F)
        # 1D CNN block, convolving along time; residual from the input.
        h = x.transpose(1, 2)                  # (batch, F, window)
        for i, conv in enumerate(self.conv):
            h = self.act(conv(h))
            if i < 2:
                h = self.drop(h)
        c = self.drop(h.transpose(1, 2) + x)   # (batch, window, F)

        # LSTM block; residual from the CNN block.
        h = c
        for i, lstm in enumerate(self.lstm):
            h, _ = lstm(h)
            if i < 2:
                h = self.drop(h)
        r = self.drop(h + c)

        # Bi-LSTM block; the last layer's summary is its forward state at the
        # last flight and its backward state at the first flight.
        h, _ = self.bi1(r)
        h, _ = self.bi2(self.drop(h))
        u = self.bi2_units
        summary = torch.cat([h[:, -1, :u], h[:, 0, u:]], dim=-1)
        return self.head(summary).squeeze(-1)


def penalty(model, l1, l2):
    """LASSO (l1), ridge (l2) or elastic net (both) on weight matrices."""
    if l1 == 0 and l2 == 0:
        return 0.0
    weights = [p for n, p in model.named_parameters()
               if "weight" in n and p.dim() > 1]
    return (l1 * sum(w.abs().sum() for w in weights)
            + l2 * sum(w.pow(2).sum() for w in weights))


def predict(model, X, batch=2048):
    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(X), batch):
            out.append(model(torch.from_numpy(X[i:i + batch]).to(DEVICE)).cpu().numpy())
    return np.concatenate(out) * RUL_CAP


def rmse(pred, true):
    return float(np.sqrt(np.mean((pred - true) ** 2)))


def train_model(cfg, X_tr, y_tr, X_va, y_va, on_epoch=None, verbose=False):
    """Train with RMSE loss and early stopping on validation RMSE. Returns the
    model with its best epoch's weights and the validation RMSE per epoch."""
    torch.manual_seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    loader = DataLoader(
        TensorDataset(torch.from_numpy(X_tr), torch.from_numpy(y_tr / RUL_CAP)),
        batch_size=cfg["batch"], shuffle=True)
    model = ConvBiLSTM(X_tr.shape[2], cfg).to(DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["lr"])

    history, best_state, best, waited = [], None, np.inf, 0
    for epoch in range(1, cfg["epochs"] + 1):
        model.train()
        total = 0.0
        for xb, yb in loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            optimizer.zero_grad()
            mse = torch.mean((model(xb) - yb) ** 2)
            loss = torch.sqrt(mse + 1e-12) + penalty(model, cfg["l1"], cfg["l2"])
            loss.backward()
            optimizer.step()
            total += mse.item() * len(xb)
        val_rmse = rmse(predict(model, X_va), y_va)
        history.append(val_rmse)
        if verbose:
            print(f"epoch {epoch:3d}  train RMSE {np.sqrt(total / len(X_tr)) * RUL_CAP:6.2f}"
                  f"  val RMSE {val_rmse:6.2f}")
        if on_epoch is not None:
            on_epoch(epoch, val_rmse)
        if val_rmse < best:
            best, best_state, waited = val_rmse, copy.deepcopy(model.state_dict()), 0
        else:
            waited += 1
            if waited >= cfg["patience"]:
                if verbose:
                    print(f"early stop: no improvement for {waited} epochs")
                break
    model.load_state_dict(best_state)
    return model, history


# ---------------------------------------------------------------- script
def main():
    parser = argparse.ArgumentParser()
    for key, value in DEFAULTS.items():
        parser.add_argument(f"--{key}", type=type(value), default=value)
    cfg = vars(parser.parse_args())

    train, val, test, features = load_data()
    w = cfg["window"]
    X_tr, y_tr, _ = make_windows(train, features, w)
    X_va, y_va, _ = make_windows(val, features, w)
    X_va_last, y_va_last, _ = make_windows(val, features, w, last_only=True)
    X_te, _, te_ids = make_windows(test, features, w, with_target=False,
                                   last_only=True)
    print(f"{len(features)} features: {features}\ndevice {DEVICE}")
    print(f"train windows {X_tr.shape}, val windows {X_va.shape}, test {X_te.shape}")

    model, history = train_model(cfg, X_tr, y_tr, X_va, y_va, verbose=True)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"\n{n_params:,} parameters; best epoch {int(np.argmin(history)) + 1}")
    print("val RMSE, all windows      : "
          f"{rmse(predict(model, X_va), y_va):.2f}"
          "  (validation also chose the stopping epoch)")
    print("val RMSE, last flight only : "
          f"{rmse(predict(model, X_va_last), y_va_last):.2f}  (true RUL ~0 here)")

    out = HERE / "conv_bilstm_test_predictions.csv"
    pd.DataFrame({"EngineID": te_ids,
                  "RUL_pred": predict(model, X_te).round(1)}).to_csv(out, index=False)
    print("test predictions saved to", out)


if __name__ == "__main__":
    main()

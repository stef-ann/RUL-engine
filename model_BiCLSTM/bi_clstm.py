"""Bi-cLSTM: residual-corrected bidirectional LSTM for RUL prediction.

Implements the model from Chowdhury et al., "Bi-cLSTM: Residual-Corrected
Bidirectional LSTM for Aero-Engine RUL Estimation" (arXiv 2603.00745):

    x_t --> projection (Linear + ReLU) --> [Bi-cLSTM block] x n_blocks --> head
    block:  h_t = BiLSTM(input)_t
            C_t = Corrector(h_t, input_t)          small feedforward network
            out_t = LayerNorm(h_t + C_t)           residual correction
    head:   each block's summary of the window is concatenated, then a linear
            layer gives the RUL. A block's summary is its forward state at the
            last flight and its backward state at the first flight, so both
            directions have read the whole window.

Training follows the paper: MSE loss, Adam, early stopping on validation
RMSE, windows of 15 flights, RUL capped at 125, flights 1-10 not used as
targets. Settings the paper does not give (sizes, learning rate, batch,
patience) are defaults here and are searched by tune_bi_clstm.py.

Inputs:  --inputs paper  features from preprocess.py: the paper's pipeline
                         plus our PCA health indicator (health,
                         health_delta, health_slope)
         --inputs ours   the feature tables from features.ipynb, as in
                         model_LSTM/lstm.py, to separate the effect of the
                         architecture from that of the preprocessing.

Run (from anywhere):  python model_BiCLSTM/preprocess.py     # once
                      python model_BiCLSTM/bi_clstm.py
                      python model_BiCLSTM/bi_clstm.py --inputs ours --window 40
Predictions are written to model_BiCLSTM/bi_clstm_test_predictions.csv.
"""

import argparse
import copy
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

HERE = Path(__file__).resolve().parent              # model_BiCLSTM/
PAPER_DIR = HERE / "features"                       # written by preprocess.py
OURS_DIR = HERE.parent / "Features"                 # written by features.ipynb
OURS_FEATURES = ["Ps30", "T50", "BPR", "htBleed", "T24", "T30",
                 "health", "health_delta", "health_slope", "Cycle"]
RUL_CAP = 125
MIN_TARGET_CYCLE = 10          # paper: cycles t <= 10 are not used as targets
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

DEFAULTS = dict(
    inputs="paper",
    window=15,      # flights per input sequence (paper: 15)
    blocks=4,       # Bi-cLSTM blocks (paper's ablation chose 4)
    proj=64,        # projection size
    hidden=64,      # LSTM units per direction
    corr=64,        # corrector hidden units
    dropout=0.0,    # not used in the paper; between blocks if > 0
    lr=1e-3,
    batch=256,
    epochs=60,      # upper limit; early stopping usually ends sooner
    patience=10,    # epochs without validation improvement before stopping
    l1=0.0,         # optional lasso / ridge, as in model_LSTM/lstm.py
    l2=0.0,
    seed=0,
)


# ---------------------------------------------------------------- data
def load_data(inputs="paper"):
    """Train, validation and test tables plus the feature list.

    'paper' features are already standardized by preprocess.py; 'ours' are
    standardized on the training engines here, as in model_LSTM/lstm.py.
    """
    if inputs == "paper":
        names = (PAPER_DIR / "feature_names.txt").read_text().split()
        tables = [pd.read_csv(PAPER_DIR / f"{s}.csv") for s in ("train", "val", "test")]
    elif inputs == "ours":
        # "Cycle" is both a feature and the flight index used for windowing,
        # so the feature gets its own column before standardizing.
        names = [f if f != "Cycle" else "Cycle_feat" for f in OURS_FEATURES]
        tables = [pd.read_csv(OURS_DIR / f"features_{s}.csv")
                  for s in ("train", "val", "test")]
        for df in tables:
            df["Cycle_feat"] = df["Cycle"].astype(float)
        train = tables[0]
        mu, sd = train[names].mean(), train[names].std()
        for df in tables:
            df[names] = (df[names] - mu) / sd
    else:
        raise ValueError(f"unknown inputs {inputs!r}")
    return (*tables, names)


def make_windows(df, features, window, with_target=True, last_only=False):
    """One window ending at every flight of every engine.

    Engines are left-padded by repeating their first row, so even the
    shortest test engine ends a full window. Windows whose last flight is
    cycle 10 or earlier are not used as training targets (paper).
    """
    X, y, ids = [], [], []
    for eid, g in df.groupby("EngineID", sort=True):
        g = g.sort_values("Cycle")
        feats = g[features].to_numpy(np.float32)
        feats = np.vstack([np.repeat(feats[:1], window - 1, axis=0), feats])
        if last_only:
            rows = [len(g) - 1]
        else:
            rows = np.flatnonzero(g["Cycle"].to_numpy() > MIN_TARGET_CYCLE)
        for r in rows:
            X.append(feats[r:r + window])
            ids.append(eid)
        if with_target:
            y.extend(np.minimum(g["RUL"].to_numpy(np.float32), RUL_CAP)[rows])
    X = np.stack(X)
    y = np.array(y, np.float32) if with_target else None
    return X, y, np.array(ids)


# ---------------------------------------------------------------- model
class Corrector(nn.Module):
    """C_t = f(h_t, x_t): a small feedforward network on the block's output
    and the block's input at the same flight."""

    def __init__(self, h_size, x_size, hidden):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(h_size + x_size, hidden), nn.ReLU(),
                                 nn.Linear(hidden, h_size))

    def forward(self, h, x):
        return self.net(torch.cat([h, x], dim=-1))


class BiCBlock(nn.Module):
    """Bidirectional LSTM followed by a residual corrector and LayerNorm."""

    def __init__(self, in_size, hidden, corr):
        super().__init__()
        self.lstm = nn.LSTM(in_size, hidden, batch_first=True, bidirectional=True)
        self.corrector = Corrector(2 * hidden, in_size, corr)
        self.norm = nn.LayerNorm(2 * hidden)
        self.hidden = hidden

    def forward(self, x):                      # x: (batch, window, in_size)
        h, _ = self.lstm(x)                    # (batch, window, 2 * hidden)
        out = self.norm(h + self.corrector(h, x))
        # Forward half at the last flight, backward half at the first flight.
        summary = torch.cat([out[:, -1, :self.hidden], out[:, 0, self.hidden:]], dim=-1)
        return out, summary


class BiCLSTM(nn.Module):
    def __init__(self, n_features, proj=64, hidden=64, blocks=4, corr=64,
                 dropout=0.0):
        super().__init__()
        self.proj = nn.Sequential(nn.Linear(n_features, proj), nn.ReLU())
        sizes = [proj] + [2 * hidden] * (blocks - 1)
        self.blocks = nn.ModuleList(BiCBlock(s, hidden, corr) for s in sizes)
        self.drop = nn.Dropout(dropout)
        self.head = nn.Linear(blocks * 2 * hidden, 1)

    def forward(self, x):                      # x: (batch, window, n_features)
        z = self.proj(x)
        summaries = []
        for block in self.blocks:
            z, s = block(z)
            summaries.append(s)
            z = self.drop(z)
        return self.head(self.drop(torch.cat(summaries, dim=-1))).squeeze(-1)


def build_model(cfg, n_features):
    return BiCLSTM(n_features, cfg["proj"], cfg["hidden"], cfg["blocks"],
                   cfg["corr"], cfg["dropout"]).to(DEVICE)


def penalty(model, l1, l2):
    """Lasso + ridge on weight matrices only (biases and LayerNorm excluded)."""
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
            xb = torch.from_numpy(X[i:i + batch]).to(DEVICE)
            out.append(model(xb).cpu().numpy())
    return np.concatenate(out) * RUL_CAP


def rmse(pred, true):
    return float(np.sqrt(np.mean((pred - true) ** 2)))


def train_model(cfg, X_tr, y_tr, X_va, y_va, on_epoch=None, verbose=False):
    """Train with early stopping on validation RMSE.

    Returns the model with the weights of its best epoch, and the validation
    RMSE per epoch. on_epoch(epoch, val_rmse) is called after every epoch;
    tune_bi_clstm.py uses it to prune unpromising trials.
    """
    torch.manual_seed(cfg["seed"])
    np.random.seed(cfg["seed"])
    loader = DataLoader(
        TensorDataset(torch.from_numpy(X_tr), torch.from_numpy(y_tr / RUL_CAP)),
        batch_size=cfg["batch"], shuffle=True)
    model = build_model(cfg, X_tr.shape[2])
    optimizer = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
    loss_fn = nn.MSELoss()

    history, best_state, best, waited = [], None, np.inf, 0
    for epoch in range(1, cfg["epochs"] + 1):
        model.train()
        total = 0.0
        for xb, yb in loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)
            optimizer.zero_grad()
            mse = loss_fn(model(xb), yb)
            loss = mse + penalty(model, cfg["l1"], cfg["l2"])
            loss.backward()
            optimizer.step()
            total += mse.item() * len(xb)       # report the fit, not the penalty
        val_rmse = rmse(predict(model, X_va), y_va)
        history.append(val_rmse)
        if verbose:
            train_rmse = np.sqrt(total / len(X_tr)) * RUL_CAP
            print(f"epoch {epoch:3d}  train RMSE {train_rmse:6.2f}  "
                  f"val RMSE {val_rmse:6.2f}")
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

    train, val, test, features = load_data(cfg["inputs"])
    w = cfg["window"]
    X_tr, y_tr, _ = make_windows(train, features, w)
    X_va, y_va, _ = make_windows(val, features, w)
    X_va_last, y_va_last, _ = make_windows(val, features, w, last_only=True)
    X_te, _, te_ids = make_windows(test, features, w, with_target=False,
                                   last_only=True)
    print(f"inputs: {cfg['inputs']} ({len(features)} features), device {DEVICE}")
    print(f"train windows {X_tr.shape}, val windows {X_va.shape}, "
          f"test {X_te.shape}")

    model, history = train_model(cfg, X_tr, y_tr, X_va, y_va, verbose=True)
    n_params = sum(p.numel() for p in model.parameters())
    best_epoch = int(np.argmin(history)) + 1
    print(f"\n{n_params:,} parameters; best epoch {best_epoch}")
    print("val RMSE, all windows      : "
          f"{rmse(predict(model, X_va), y_va):.2f}"
          "  (validation also chose the stopping epoch)")
    print("val RMSE, last flight only : "
          f"{rmse(predict(model, X_va_last), y_va_last):.2f}  (true RUL ~0 here)")

    out = HERE / "bi_clstm_test_predictions.csv"
    pd.DataFrame({"EngineID": te_ids,
                  "RUL_pred": predict(model, X_te).round(1)}).to_csv(out, index=False)
    print("test predictions saved to", out)


if __name__ == "__main__":
    main()

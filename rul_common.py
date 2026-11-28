"""Shared helpers for the model folders: raw data, engine split, PCA health indicator.

The PCA health indicator reproduces features.ipynb exactly from flight 20 on
(checked against Features/*.csv by check_against_features), and extends it
causally to flights 1-19 so models that read every flight can use it:

  health        PC1 of the six selected regime-normalized sensors, averaged
                over the last 15 flights (fewer early in life)
  health_delta  health minus the engine's mean PC1 over its first 20 flights
                (over the flights so far, before flight 20)
  health_slope  least-squares slope of PC1 over the last 20 flights (fewer
                early in life; 0 at flight 1)

Every value uses only the current and earlier flights.
"""

from pathlib import Path

import numpy as np
import pandas as pd
import scipy.io as sio
from sklearn.decomposition import PCA

ROOT = Path(__file__).resolve().parent
SETTINGS = ["Altitude", "Mach", "TRA"]

# Same constants as features.ipynb
HEALTHY_FLIGHTS = 30
LATE_FLIGHTS = 30
SMOOTH_FLIGHTS = 15
WINDOW_FLIGHTS = 20
SPEEDS = ["Nf", "NRf", "Nc", "NRc"]
HI_FEATURES = ["health", "health_delta", "health_slope"]


# ---------------------------------------------------------------- raw data
def load_raw():
    """Training and test flights with short column names, as in features.ipynb.

    Returns (train_all, test, sensors); train_all has an uncapped RUL column.
    """
    df = pd.read_csv(ROOT / "TrainingData_Engine.csv", encoding="utf-8")
    raw_cols = list(df.columns[3:27])                       # the 24 measurements
    short = SETTINGS + [c.split()[0] for c in raw_cols[3:]]
    train_all = df.rename(columns=dict(zip(raw_cols, short)))
    train_all["RUL"] = (train_all.groupby("EngineID")["Cycle"].transform("max")
                        - train_all["Cycle"])

    mat = sio.loadmat(ROOT / "Testing_DataSet" / "TestingData_Engine.mat",
                      squeeze_me=True, struct_as_record=False)
    assert ([str(v).split()[0] for v in mat["Variable_List"]]
            == [c.split()[0] for c in raw_cols])
    runs = []
    for engine_id, run in enumerate(mat["Testing_EngineRun"], start=1):
        frame = pd.DataFrame(run.Data, columns=short)
        frame.insert(0, "EngineID", engine_id)
        frame.insert(1, "Cycle", np.arange(1, len(frame) + 1))
        frame.insert(2, "Regime", run.Regime.astype(int))
        runs.append(frame)
    test = pd.concat(runs, ignore_index=True)
    return train_all, test, short[3:]


def split_engines(train_all):
    """Same 208 / 52 engine split as features.ipynb (validation IDs read from
    Features/features_val.csv)."""
    val_ids = set(pd.read_csv(ROOT / "Features" / "features_val.csv")["EngineID"])
    is_val = train_all["EngineID"].isin(val_ids)
    return (train_all[~is_val].reset_index(drop=True),
            train_all[is_val].reset_index(drop=True))


# ---------------------------------------------------------------- PCA HI
def _slope(y):
    x = np.arange(len(y)) - (len(y) - 1) / 2
    return float(x @ y / (x @ x))


class PCAHealthIndicator:
    """Healthy-baseline regime normalization, Fisher selection and PCA, fitted
    on the training engines only, as in features.ipynb."""

    def fit(self, train, sensors):
        healthy = train[train["Cycle"] <= HEALTHY_FLIGHTS]
        self.mean = healthy.groupby("Regime")[sensors].mean()
        self.std = healthy.groupby("Regime")[sensors].std()
        self.sensors = sensors

        z = self.normalize(train)
        early = z[train["Cycle"] <= HEALTHY_FLIGHTS]
        late = z[train["RUL"] < LATE_FLIGHTS]
        fisher = ((late.mean() - early.mean()) ** 2
                  / (late.var() + early.var())).fillna(0).sort_values(ascending=False)
        self.selected = [s for s in fisher.index[fisher >= 2] if s not in SPEEDS]

        self.pca = PCA().fit(z[self.selected])
        pc1 = self.pca.transform(z[self.selected])[:, 0]
        self.sign = -np.sign(np.corrcoef(pc1, train["RUL"])[0, 1])  # up = degraded
        return self

    def normalize(self, frame):
        """Z-score each sensor within its regime against the healthy baseline."""
        mean = self.mean.reindex(frame["Regime"]).to_numpy()
        std = self.std.reindex(frame["Regime"]).to_numpy()
        z = (frame[self.sensors].to_numpy() - mean) / np.where(std > 1e-9, std, np.inf)
        return pd.DataFrame(z, columns=self.sensors, index=frame.index)

    def transform(self, frame):
        """health, health_delta, health_slope for every flight of every engine."""
        z = self.normalize(frame)
        pc1 = pd.Series(self.sign * self.pca.transform(z[self.selected])[:, 0],
                        index=frame.index)
        engine = frame["EngineID"]
        out = pd.DataFrame(index=frame.index)
        out["health"] = pc1.groupby(engine).transform(
            lambda s: s.rolling(SMOOTH_FLIGHTS, min_periods=1).mean())
        start = (pc1.where(frame["Cycle"] <= WINDOW_FLIGHTS).groupby(engine)
                 .transform(lambda s: s.expanding().mean()))
        out["health_delta"] = out["health"] - start
        out["health_slope"] = pc1.groupby(engine).transform(
            lambda s: s.rolling(WINDOW_FLIGHTS, min_periods=2)
            .apply(_slope, raw=True)).fillna(0.0)
        return out


def check_against_features(hi, train):
    """The indicator must equal features.ipynb's from flight 20 on."""
    ref = pd.read_csv(ROOT / "Features" / "features_train.csv")
    mine = pd.concat([train[["EngineID", "Cycle"]], hi.transform(train)], axis=1)
    merged = ref.merge(mine, on=["EngineID", "Cycle"], suffixes=("", "_new"))
    assert len(merged) == len(ref)
    for col in HI_FEATURES:
        assert np.allclose(merged[col], merged[f"{col}_new"]), col

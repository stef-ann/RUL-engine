"""Preprocessing from the Bi-cLSTM paper (Chowdhury et al., arXiv 2603.00745),
plus our PCA health indicator.

Builds per-flight feature tables from the raw engine data the way the paper
does for its multi-condition subsets (FD002/FD004):

  1. K-means (k = 6) on the three operating settings -> regime per flight.
  2. Z-score every sensor within its regime, using fleet-wide statistics.
  3. Standardize the three operating settings globally and keep them.
  4. Random Forest on the training flights; drop sensors whose importance
     is below 1e-3.
  5. Exponentially weighted smoothing, x_hat_t = beta * x_hat_(t-1) + (1 - beta) * x_t
     with beta = 0.98, per engine; both raw and smoothed features are kept.
  6. Target: RUL capped at 125.

Added to the paper's features: our PCA health indicator (health,
health_delta, health_slope from rul_common.py, identical to features.ipynb
from flight 20 on). Turn it off with --no-hi to run the paper's inputs alone.

Every fitted step (K-means, regime statistics, settings scaler, Random
Forest, PCA) uses only the 208 training engines. The 52 validation engines
are the same ones features.ipynb holds out, so results are comparable with
the LSTM in model_LSTM/.

Run (from anywhere):  python model_BiCLSTM/preprocess.py
Writes model_BiCLSTM/features/{train,val,test}.csv and feature_names.txt.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import adjusted_rand_score

HERE = Path(__file__).resolve().parent           # model_BiCLSTM/
sys.path.insert(0, str(HERE.parent))
from rul_common import (HI_FEATURES, SETTINGS, PCAHealthIndicator,  # noqa: E402
                        load_raw, split_engines)

OUT_DIR = HERE / "features"

N_REGIMES = 6
BETA = 0.98            # EWMA smoothing factor from the paper
RF_MIN_IMPORTANCE = 1e-3
RUL_CAP = 125


class Preprocessor:
    """Fits every step on the training engines, then applies it unchanged."""

    def fit(self, train, sensors, use_hi=True):
        self.sensors = sensors

        # 1. Regimes from the operating settings.
        self.kmeans = KMeans(N_REGIMES, n_init=10, random_state=0)
        clusters = self.kmeans.fit_predict(train[SETTINGS])
        ari = adjusted_rand_score(train["Regime"], clusters)
        print(f"K-means regimes vs the data's regime labels: "
              f"adjusted Rand index {ari:.3f}")

        # 2. Per-regime sensor statistics (fleet-wide, all training flights).
        frame = train[sensors].assign(cluster=clusters)
        self.mean = frame.groupby("cluster")[sensors].mean()
        self.std = frame.groupby("cluster")[sensors].std()

        # 3. Global scaler for the settings.
        self.set_mean = train[SETTINGS].mean()
        self.set_std = train[SETTINGS].std()

        # 4. Random Forest feature selection on normalized sensors + settings.
        z = self._normalize(train)
        target = np.minimum(train["RUL"], RUL_CAP)
        rf = RandomForestRegressor(n_estimators=100, min_samples_leaf=5,
                                   n_jobs=-1, random_state=0)
        rf.fit(z[sensors + SETTINGS], target)
        importance = pd.Series(rf.feature_importances_, index=sensors + SETTINGS)
        self.importance = importance.sort_values(ascending=False)
        self.selected = [s for s in sensors if importance[s] >= RF_MIN_IMPORTANCE]

        # Our PCA health indicator, standardized on the training flights.
        self.hi = PCAHealthIndicator().fit(train, sensors) if use_hi else None
        if self.hi is not None:
            h = self.hi.transform(train)
            self.hi_mean, self.hi_std = h.mean(), h.std()
        return self

    def _normalize(self, frame):
        clusters = self.kmeans.predict(frame[SETTINGS])
        mean = self.mean.reindex(clusters).to_numpy()
        std = self.std.reindex(clusters).to_numpy()
        # Sensors that are constant within a regime carry no information: 0.
        z = (frame[self.sensors].to_numpy() - mean) / np.where(std > 1e-9, std, np.inf)
        out = pd.DataFrame(z, columns=self.sensors, index=frame.index)
        out[SETTINGS] = (frame[SETTINGS] - self.set_mean) / self.set_std
        return out

    def transform(self, frame):
        """One row per flight: raw + EWMA-smoothed features, the health
        indicator, and the capped RUL."""
        z = self._normalize(frame)
        cols = self.selected + SETTINGS
        smooth = (z[cols].groupby(frame["EngineID"])
                  .transform(lambda s: s.ewm(alpha=1 - BETA, adjust=False).mean()))
        out = frame[["EngineID", "Cycle"]].copy()
        out[cols] = z[cols]
        out[[f"{c}_ewm" for c in cols]] = smooth.to_numpy()
        if self.hi is not None:
            out[HI_FEATURES] = (self.hi.transform(frame) - self.hi_mean) / self.hi_std
        if "RUL" in frame:
            out["RUL"] = np.minimum(frame["RUL"], RUL_CAP)
        return out

    @property
    def feature_names(self):
        cols = self.selected + SETTINGS
        names = cols + [f"{c}_ewm" for c in cols]
        return names + (HI_FEATURES if self.hi is not None else [])


def check_causal(prep, frame, engine_id, flight):
    """Features at a flight must not change when later flights are removed."""
    source = frame[frame["EngineID"] == engine_id].reset_index(drop=True)
    cut = prep.transform(source[source["Cycle"] <= flight].reset_index(drop=True))
    full = prep.transform(source)
    names = prep.feature_names
    assert np.allclose(cut[names].iloc[-1].to_numpy(),
                       full.loc[full["Cycle"] == flight, names].to_numpy()[0])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--no-hi", action="store_true",
                        help="leave out our PCA health indicator")
    args = parser.parse_args()

    train_all, test, sensors = load_raw()
    train, val = split_engines(train_all)
    print(f"train {train['EngineID'].nunique()} engines, "
          f"val {val['EngineID'].nunique()}, test {test['EngineID'].nunique()}")

    prep = Preprocessor().fit(train, sensors, use_hi=not args.no_hi)
    print("\nRandom Forest importance (sensors below "
          f"{RF_MIN_IMPORTANCE:g} are dropped):")
    for name, value in prep.importance.items():
        mark = "" if name in SETTINGS else (
            "  kept" if name in prep.selected else "  dropped")
        print(f"  {name:10s} {value:.4f}{mark}")
    print(f"\n{len(prep.selected)} sensors kept: {prep.selected}")
    print(f"PCA health indicator: {'included' if prep.hi else 'left out'}")

    for engine_id, flight in [(train["EngineID"].iloc[0], 60), (val["EngineID"].iloc[0], 12)]:
        check_causal(prep, train_all, engine_id, flight)
    check_causal(prep, test, 1, 15)

    OUT_DIR.mkdir(exist_ok=True)
    for name, frame in [("train", train), ("val", val), ("test", test)]:
        table = prep.transform(frame)
        assert not table[prep.feature_names].isna().any().any()
        table.to_csv(OUT_DIR / f"{name}.csv", index=False)
        print(f"wrote features/{name}.csv  {table.shape}")
    (OUT_DIR / "feature_names.txt").write_text("\n".join(prep.feature_names))


if __name__ == "__main__":
    main()

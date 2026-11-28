"""Preprocessing from Hong et al., "Remaining Useful Life Prognosis for
Turbofan Engine Using Explainable Deep Neural Networks with Dimensionality
Reduction", Sensors 2020, 20(22), 6626, plus our PCA health indicator.

The paper works on FD001 (one operating condition). Its steps, adapted to
our six-regime data:

  1. Min-max scaling to [0, 1]. Paper: global. Here: within each regime,
     because raw readings are dominated by the regime (README, Regime
     normalization). Fitted on the training engines.
  2. Feature selection by Pearson correlation with RUL: drop sensors whose
     |r| is below a threshold. The paper's best result (RMSE 10.41 on
     FD001) excluded sensors under 30%, so the default is 0.3. Sensors that
     are constant within every regime have no correlation and are dropped.
  3. Target: RUL capped at 125. The paper does not state a cap; 125 keeps
     results comparable with our other models.

Added: our PCA health indicator (health, health_delta, health_slope from
rul_common.py), min-max scaled on the training engines. It is always kept,
whatever its correlation. Turn it off with --no-hi.

Run (from anywhere):  python model_ConvBiLSTM/preprocess.py
                      python model_ConvBiLSTM/preprocess.py --corr 0.6
Writes model_ConvBiLSTM/features/{train,val,test}.csv and feature_names.txt.
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent           # model_ConvBiLSTM/
sys.path.insert(0, str(HERE.parent))
from rul_common import (HI_FEATURES, PCAHealthIndicator, load_raw,  # noqa: E402
                        split_engines)

OUT_DIR = HERE / "features"
RUL_CAP = 125


class Preprocessor:
    def fit(self, train, sensors, corr=0.3, use_hi=True):
        self.sensors = sensors
        self.lo = train.groupby("Regime")[sensors].min()
        self.hi_ = train.groupby("Regime")[sensors].max()

        scaled = self._scale(train)
        with np.errstate(invalid="ignore", divide="ignore"):
            r = scaled.corrwith(train["RUL"])      # Pearson; NaN if constant
        self.corr = r.reindex(r.abs().sort_values(ascending=False).index)
        self.selected = [s for s in sensors if abs(r[s]) >= corr]  # NaN fails

        self.hi = PCAHealthIndicator().fit(train, sensors) if use_hi else None
        if self.hi is not None:
            h = self.hi.transform(train)
            self.h_lo, self.h_hi = h.min(), h.max()
        return self

    def _scale(self, frame):
        lo = self.lo.reindex(frame["Regime"]).to_numpy()
        hi = self.hi_.reindex(frame["Regime"]).to_numpy()
        span = hi - lo
        z = (frame[self.sensors].to_numpy() - lo) / np.where(span > 1e-9, span, np.inf)
        return pd.DataFrame(z, columns=self.sensors, index=frame.index)

    def transform(self, frame):
        out = frame[["EngineID", "Cycle"]].copy()
        out[self.selected] = self._scale(frame)[self.selected]
        if self.hi is not None:
            h = self.hi.transform(frame)
            out[HI_FEATURES] = (h - self.h_lo) / (self.h_hi - self.h_lo)
        if "RUL" in frame:
            out["RUL"] = np.minimum(frame["RUL"], RUL_CAP)
        return out

    @property
    def feature_names(self):
        return self.selected + (HI_FEATURES if self.hi is not None else [])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--corr", type=float, default=0.3,
                        help="drop sensors with |Pearson r| with RUL below this")
    parser.add_argument("--no-hi", action="store_true",
                        help="leave out our PCA health indicator")
    args = parser.parse_args()

    train_all, test, sensors = load_raw()
    train, val = split_engines(train_all)
    prep = Preprocessor().fit(train, sensors, args.corr, use_hi=not args.no_hi)

    print(f"Pearson correlation with RUL (training engines, per-regime "
          f"min-max); threshold |r| >= {args.corr:g}:")
    for name, value in prep.corr.items():
        mark = "kept" if name in prep.selected else "dropped"
        print(f"  {name:10s} {value:+.3f}  {mark}")
    print(f"\n{len(prep.selected)} sensors kept: {prep.selected}")
    print(f"PCA health indicator: {'included' if prep.hi else 'left out'}")

    OUT_DIR.mkdir(exist_ok=True)
    for name, frame in [("train", train), ("val", val), ("test", test)]:
        table = prep.transform(frame)
        assert not table[prep.feature_names].isna().any().any()
        table.to_csv(OUT_DIR / f"{name}.csv", index=False)
        print(f"wrote features/{name}.csv  {table.shape}")
    (OUT_DIR / "feature_names.txt").write_text("\n".join(prep.feature_names))


if __name__ == "__main__":
    main()

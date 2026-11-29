"""Presentation figures for the final LSTM.

Reads results/ written by validate_lstm.py and predict_lstm.py, and the
feature tables in ../Features. Saves PNGs to figures/:

  01_rmse_per_epoch.png            train / tune / holdout RMSE per epoch, 5 seeds
  02_holdout_rmse_by_seed.png      holdout RMSE of each seed and of their mean
  03_holdout_predicted_vs_true.png every holdout flight: predicted vs true RUL
  04_holdout_engines.png           RUL over life for six holdout engines
  05_holdout_error_by_rul.png      error distribution by true remaining life
  06_test_predictions.png          test engines: predicted RUL and its spread
  07_test_trajectories.png         predicted RUL along each test engine's flights
  08_test_health_vs_predicted.png  health indicator vs predicted RUL (test)

The Optuna search figures are in colab_figures/.

Run (from anywhere):  python LSTM_FINAL/plot_lstm.py
"""

import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from final_setup import FIG_DIR, HERE, RESULTS_DIR, SEEDS
from lstm import RUL_CAP

ROOT = HERE.parent

# Same style as colab_figures/plot_colab_results.py
SURFACE, INK, INK_2, MUTED = "#fcfcfb", "#0b0b0b", "#52514e", "#898781"
GRID, AXIS, ENGINE_LINE = "#e1e0d9", "#c3c2b7", "#b5b4ad"
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"     # categorical slots 1-3
BLUE_DARK, BLUE_LIGHT = "#184f95", "#b7d3f6"
plt.rcParams.update({
    "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
    "figure.dpi": 110, "font.family": ["Segoe UI", "DejaVu Sans"], "font.size": 9,
    "text.color": INK, "axes.labelcolor": INK_2, "axes.titlecolor": INK,
    "axes.titlesize": 10.5, "axes.titlelocation": "left", "axes.titleweight": "semibold",
    "axes.edgecolor": AXIS, "axes.linewidth": 0.8, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "axes.axisbelow": True,
    "grid.color": GRID, "grid.linewidth": 0.7, "xtick.color": MUTED, "ytick.color": MUTED,
    "xtick.labelcolor": INK_2, "ytick.labelcolor": INK_2, "legend.frameon": False,
    "lines.linewidth": 2,
})


def save(fig, name):
    fig.savefig(FIG_DIR / name, dpi=150)
    plt.close(fig)
    print("saved figures/" + name)


FIG_DIR.mkdir(exist_ok=True)
summary = json.loads((RESULTS_DIR / "validation_metrics.json").read_text())
cfg, chosen = summary["config"], summary["config"]["epochs"]
history = pd.read_csv(RESULTS_DIR / "training_history.csv")
hold = pd.read_csv(RESULTS_DIR / "holdout_predictions.csv")
test_pred = pd.read_csv(RESULTS_DIR / "test_predictions.csv")
test_traj = pd.read_csv(RESULTS_DIR / "test_trajectories.csv")
ens = summary["metrics"]["ensemble"]["all_windows"]
n_hold = summary["holdout_engines"]

# ---------------------------------------------------------------- 01 RMSE per epoch
fig, ax = plt.subplots(figsize=(8, 4.6), layout="constrained")
stats = history.groupby("epoch")[["train", "tune", "holdout"]].agg(["mean", "min", "max"])
epochs = stats.index.to_numpy()
series = [("train", "Training engines (208)", BLUE),
          ("tune", "Tune engines (26)", AQUA),
          ("holdout", f"Holdout engines ({n_hold})", ORANGE)]
for key, label, color in series:
    ax.fill_between(epochs, stats[(key, "min")], stats[(key, "max")],
                    color=color, alpha=0.15, linewidth=0)
    ax.plot(epochs, stats[(key, "mean")], color=color, label=label)
    ax.annotate(label.split(" (")[0], xy=(epochs[-1], stats[(key, "mean")].iloc[-1]),
                xytext=(6, 0), textcoords="offset points", va="center", color=INK_2)
ax.axvline(chosen, color=MUTED, linestyle="--", linewidth=1)
ax.text(chosen + 0.3, ax.get_ylim()[1] * 0.97, f"epoch {chosen}: chosen in tuning,\nweights kept here",
        va="top", color=INK_2)
ax.set(title="RMSE per training epoch (line: mean of 5 seeds, band: min to max)",
       xlabel="Epoch", ylabel="RMSE (flights), every flight scored")
ax.set_xlim(1, epochs[-1] + 4)
ax.legend(loc="upper right", bbox_to_anchor=(0.86, 1))
save(fig, "01_rmse_per_epoch.png")

# ---------------------------------------------------------------- 02 RMSE by seed
names = [f"Seed {s}" for s in SEEDS] + ["Mean of 5 seeds"]
values = [summary["metrics"][f"seed{s}"]["all_windows"]["rmse"] for s in SEEDS] + [ens["rmse"]]
fig, ax = plt.subplots(figsize=(7, 3.6), layout="constrained")
bars = ax.barh(names[::-1], values[::-1], height=0.6,
               color=[BLUE_DARK] + [BLUE] * len(SEEDS))
for b, v in zip(bars, values[::-1]):
    ax.text(b.get_width() + 0.1, b.get_y() + b.get_height() / 2, f"{v:.2f}",
            va="center", color=INK_2)
ax.set(title=f"Holdout RMSE at epoch {chosen} ({n_hold} engines never used for any choice)",
       xlabel="RMSE (flights), every flight scored")
ax.grid(axis="y", visible=False)
ax.set_xlim(0, max(values) * 1.15)
save(fig, "02_holdout_rmse_by_seed.png")

# ---------------------------------------------------------------- 03 predicted vs true
fig, ax = plt.subplots(figsize=(5.6, 5.2), layout="constrained")
ax.scatter(hold["RUL_true"], hold["RUL_pred"], s=6, color=BLUE, alpha=0.18, linewidth=0)
ax.plot([0, RUL_CAP], [0, RUL_CAP], color=INK_2, linewidth=1, linestyle="--")
ax.text(RUL_CAP * 0.62, RUL_CAP * 0.66, "perfect prediction", rotation=45, color=INK_2,
        ha="center", va="bottom", rotation_mode="anchor")
ax.set(title="Holdout engines: predicted vs true RUL, every flight",
       xlabel=f"True RUL (flights, capped at {RUL_CAP})", ylabel="Predicted RUL (mean of 5 seeds)")
ax.set_xlim(-3, RUL_CAP + 8)
ax.set_ylim(-3, max(RUL_CAP, hold["RUL_pred"].max()) + 8)
ax.text(0.03, 0.97, f"{len(hold):,} flights, {n_hold} engines\nRMSE {ens['rmse']:.2f}   "
        f"MAE {ens['mae']:.2f}   bias {ens['bias']:+.2f}",
        transform=ax.transAxes, va="top", color=INK_2)
save(fig, "03_holdout_predicted_vs_true.png")

# ---------------------------------------------------------------- 04 six holdout engines
lengths = hold.groupby("EngineID")["Cycle"].max().sort_values()
picks = lengths.index[np.linspace(0, len(lengths) - 1, 6).round().astype(int)]
seed_cols = [f"pred_seed{s}" for s in SEEDS]
fig, axes = plt.subplots(2, 3, figsize=(11, 5.8), layout="constrained", sharey=True)
for ax, eid in zip(axes.flat, picks):
    g = hold[hold["EngineID"] == eid]
    err = np.sqrt(np.mean((g["RUL_pred"] - g["RUL_true"]) ** 2))
    ax.fill_between(g["Cycle"], g[seed_cols].min(axis=1), g[seed_cols].max(axis=1),
                    color=BLUE_LIGHT, linewidth=0, label="Seed range")
    ax.plot(g["Cycle"], g["RUL_true"], color=INK_2, linewidth=1.5, label="True RUL (capped)")
    ax.plot(g["Cycle"], g["RUL_pred"], color=BLUE, label="Predicted (mean of 5 seeds)")
    ax.set_title(f"Engine {eid}: {lengths[eid]} flights, RMSE {err:.1f}")
    ax.set_xlabel("Flight")
for ax in axes[:, 0]:
    ax.set_ylabel("RUL (flights)")
axes[0, 0].legend(loc="lower left")
fig.suptitle("Holdout engines from shortest to longest life", x=0.01, ha="left",
             fontweight="semibold", fontsize=11)
save(fig, "04_holdout_engines.png")

# ---------------------------------------------------------------- 05 error by true RUL
edges = [0, 25, 50, 75, 100, RUL_CAP]
labels = [f"{a}–{b - 1}" for a, b in zip(edges[:-1], edges[1:])] + [f"{RUL_CAP} (capped)"]
bins = np.digitize(hold["RUL_true"], edges[1:-1] + [RUL_CAP])
error = hold["RUL_pred"] - hold["RUL_true"]
groups = [error[bins == i].to_numpy() for i in range(len(labels))]
fig, ax = plt.subplots(figsize=(8, 4.4), layout="constrained")
box = ax.boxplot(groups, tick_labels=labels, widths=0.55, patch_artist=True, showfliers=False,
                 medianprops=dict(color=BLUE_DARK, linewidth=2),
                 boxprops=dict(facecolor=BLUE_LIGHT, edgecolor=BLUE),
                 whiskerprops=dict(color=BLUE), capprops=dict(color=BLUE))
ax.axhline(0, color=INK_2, linewidth=1)
for i, g in enumerate(groups, start=1):
    rmse_bin = np.sqrt(np.mean(g ** 2))
    ax.text(i, ax.get_ylim()[1], f"RMSE {rmse_bin:.1f}\nn = {len(g):,}", ha="center",
            va="top", color=INK_2, fontsize=8)
ax.set(title="Holdout error by true remaining life (box: middle 50%, whiskers: 1.5 IQR)",
       xlabel="True RUL (flights)", ylabel="Predicted − true RUL (flights)")
ax.set_ylim(ax.get_ylim()[0], ax.get_ylim()[1] + 12)
ax.text(0.99, 0.02, "above 0: predicts more life than remains (late)", transform=ax.transAxes,
        ha="right", color=MUTED, fontsize=8)
save(fig, "05_holdout_error_by_rul.png")

# ---------------------------------------------------------------- 06 test predictions
fig, axes = plt.subplots(1, 2, figsize=(11, 4.4), layout="constrained", width_ratios=[1.5, 1])
ax = axes[0]
yerr = np.vstack([test_pred["RUL_pred"] - test_pred["RUL_min"],
                  test_pred["RUL_max"] - test_pred["RUL_pred"]])
ax.errorbar(test_pred["flights_observed"], test_pred["RUL_pred"], yerr=yerr, fmt="o",
            markersize=4.5, color=BLUE, ecolor=BLUE_LIGHT, elinewidth=1.5,
            markeredgecolor=SURFACE, markeredgewidth=0.8)
ax.set(title="Test engines: predicted RUL at the last observed flight",
       xlabel="Flights observed so far", ylabel="Predicted RUL (flights)")
ax.text(0.99, 0.97, "dot: mean of 5 seeds; bar: seed min to max", transform=ax.transAxes,
        ha="right", va="top", color=INK_2)
ax = axes[1]
ax.hist(test_pred["RUL_pred"], bins=np.arange(0, RUL_CAP + 15, 10), color=BLUE,
        edgecolor=SURFACE, linewidth=2)
ax.set(title="Distribution of predicted RUL", xlabel="Predicted RUL (flights)",
       ylabel="Test engines")
ax.grid(axis="x", visible=False)
save(fig, "06_test_predictions.png")

# ---------------------------------------------------------------- 07 test trajectories
fig, ax = plt.subplots(figsize=(8, 4.6), layout="constrained")
for _, g in test_traj.groupby("EngineID"):
    ax.plot(g["Cycle"], g["RUL_pred"], color=ENGINE_LINE, linewidth=0.6, alpha=0.7)
last = test_traj.groupby("EngineID").tail(1)
ax.scatter(last["Cycle"], last["RUL_pred"], s=14, color=BLUE, edgecolor=SURFACE,
           linewidth=0.8, zorder=3, label="Last observed flight (the reported prediction)")
ax.plot([], [], color=ENGINE_LINE, linewidth=1, label="Prediction at each earlier flight")
ax.set(title="Predicted RUL along each test engine's observed flights (100 engines)",
       xlabel="Flight", ylabel="Predicted RUL (flights)")
ax.legend(loc="upper right")
save(fig, "07_test_trajectories.png")

# ---------------------------------------------------------------- 08 health vs predicted RUL
# Same layout as colab_figures/01_health_vs_predicted_rul.png, with these predictions.
test = pd.read_csv(ROOT / "Features" / "features_test.csv")[["EngineID", "Cycle", "health"]]
train = pd.read_csv(ROOT / "Features" / "features_train.csv")[["EngineID", "RUL", "health"]]
test = test.merge(test_pred[["EngineID", "RUL_pred"]], on="EngineID", validate="many_to_one")
test["RUL_est"] = (test["RUL_pred"] + test.groupby("EngineID")["Cycle"].transform("max")
                   - test["Cycle"])
last = test.loc[test.groupby("EngineID")["Cycle"].idxmax()]
HORIZON = 250
fleet = train[train["RUL"] <= HORIZON].groupby("RUL")["health"].median()

fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), layout="constrained", width_ratios=[1.5, 1])
ax = axes[0]
for _, g in test[test["RUL_est"] <= HORIZON].groupby("EngineID"):
    ax.plot(-g["RUL_est"], g["health"], color=ENGINE_LINE, linewidth=0.4, alpha=0.5)
ax.plot(-fleet.index, fleet.to_numpy(), color=BLUE, label="Training fleet median")
ax.plot([], [], color=ENGINE_LINE, linewidth=1, label="Test engines (placed by predicted RUL)")
ax.set(title="Test health indicator vs predicted flights before retirement",
       xlabel="Predicted flights before retirement", ylabel="PC1, smoothed (higher = more degraded)")
ax.legend(loc="upper left")
rho = last["health"].corr(last["RUL_pred"], method="spearman")
ax = axes[1]
ax.scatter(last["health"], last["RUL_pred"], s=30, color=BLUE, edgecolor=SURFACE, linewidth=1,
           zorder=3)
ax.set(title="Indicator at last observed flight", xlabel="PC1, smoothed",
       ylabel="Predicted RUL (flights)")
ax.set_ylim(bottom=0)
ax.text(0.98, 0.97, f"{len(last)} engines, Spearman ρ = {rho:.2f}", transform=ax.transAxes,
        ha="right", va="top", color=INK_2)
save(fig, "08_test_health_vs_predicted.png")

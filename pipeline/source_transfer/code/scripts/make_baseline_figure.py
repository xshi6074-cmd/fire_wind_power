"""Figure for the Block 1 baseline: metrics + a one-week trace."""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
FEATURES = ROOT / "data" / "features"
OUT = ROOT / "docs" / "assets" / "block1"
OUT.mkdir(parents=True, exist_ok=True)

MODELS = ["P_phy", "LGBM_direct", "P_phy+LGBM_residual"]
LABELS = ["P$_{phy}$", "LGBM direct", "P$_{phy}$ + residual"]
COLORS = ["#9aa5b1", "#f2994a", "#2f80ed"]
SITES = ["kelmarsh", "penmanshiel"]
SITE_LABELS = ["Kelmarsh", "Penmanshiel"]


def main() -> None:
    metrics = pd.read_csv(FEATURES / "_baseline_metrics.csv")
    preds = pd.read_parquet(FEATURES / "_baseline_test_predictions.parquet")

    fig = plt.figure(figsize=(12.5, 3.6), constrained_layout=True)
    gs = fig.add_gridspec(1, 3, width_ratios=[1.0, 1.0, 1.6])

    for idx, metric in enumerate(["rmse", "mae"]):
        ax = fig.add_subplot(gs[0, idx])
        x = np.arange(len(SITES))
        width = 0.26
        for k, (model, label, color) in enumerate(zip(MODELS, LABELS, COLORS)):
            vals = [
                float(metrics[(metrics.site == s) & (metrics.model == model)][metric].iloc[0])
                for s in SITES
            ]
            bars = ax.bar(x + (k - 1) * width, vals, width, label=label, color=color)
            for bar, v in zip(bars, vals):
                ax.text(bar.get_x() + bar.get_width() / 2, v, f"{v:,.0f}",
                        ha="center", va="bottom", fontsize=7)
        ax.set_xticks(x)
        ax.set_xticklabels(SITE_LABELS)
        ax.set_ylabel("RMSE (kW)" if metric == "rmse" else "MAE (kW)")
        ax.set_title("(a) RMSE" if metric == "rmse" else "(b) MAE", loc="left", fontsize=10)
        ax.grid(axis="y", alpha=0.3)
        ax.set_axisbelow(True)
        if metric == "rmse":
            ax.legend(frameon=False, fontsize=7, loc="upper left")

    ax = fig.add_subplot(gs[0, 2])
    site = "penmanshiel"
    sub = preds[preds.site == site].set_index("timestamp_utc").sort_index()
    window = sub.loc["2022-01-08":"2022-01-15"]
    ax.plot(window.index, window.p_obs_kw / 1e3, color="black", lw=1.4, label="observed")
    ax.plot(window.index, window.p_phy_wake_kw / 1e3, color="#9aa5b1", lw=1.2,
            ls="--", label="P$_{phy}$")
    ax.plot(window.index, window.p_pred_kw / 1e3, color="#2f80ed", lw=1.2,
            label="P$_{phy}$ + residual")
    ax.set_ylabel("Farm power (MW)")
    ax.set_title("(c) Penmanshiel, one test week (2022-01)", loc="left", fontsize=10)
    ax.grid(alpha=0.3)
    ax.legend(frameon=False, fontsize=7, ncol=3, loc="upper left")
    ax.tick_params(axis="x", labelrotation=20, labelsize=7)

    fig.suptitle("Block 1 baseline: physical prior vs LightGBM (test 2022+)", fontsize=11)
    path = OUT / "fig01_baseline_metrics.png"
    fig.savefig(path, dpi=200)
    print(f"saved {path}")


if __name__ == "__main__":
    main()

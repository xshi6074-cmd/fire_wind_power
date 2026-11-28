"""Figure: protocol-aligned forecast v0 (per-turbine RMSE by lead bin)."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
FEATURES = ROOT / "data" / "features"
OUT = ROOT / "docs" / "assets" / "block1"

BINS = ["1-6h", "7-12h", "13-24h"]
MODELS = ["persist", "curve", "lgbm"]
LABELS = ["persistence", "P$_phy$ curve", "LGBM"]
COLORS = ["#9aa5b1", "#f2994a", "#2f80ed"]


def main() -> None:
    df = pd.read_csv(FEATURES / "_aligned_forecast_metrics.csv")
    fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.2), constrained_layout=True, sharey=True)
    for ax, site in zip(axes, ["kelmarsh", "penmanshiel"]):
        sub = df[df.site == site]
        for model, label, color in zip(MODELS, LABELS, COLORS):
            vals = [float(sub[(sub.horizon == b) & (sub.model == model)]["rmse"].iloc[0])
                    for b in BINS]
            ax.plot(BINS, vals, marker="o", label=label, color=color, lw=1.6)
        ax.set_title(site.capitalize(), loc="left")
        ax.grid(alpha=0.3)
        ax.set_xlabel("lead time")
    axes[0].set_ylabel("per-turbine RMSE (kW)")
    axes[0].legend(frameon=False, fontsize=8)
    fig.suptitle("Aligned forecast v0: 24 hourly leads, test 2023-11..12 (ERA5 proxy)",
                 fontsize=10)
    path = OUT / "fig03_aligned_forecast_rmse.png"
    fig.savefig(path, dpi=200)
    print(f"saved {path}")


if __name__ == "__main__":
    main()

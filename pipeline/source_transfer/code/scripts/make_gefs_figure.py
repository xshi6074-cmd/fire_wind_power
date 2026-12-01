"""Figure: GEFS weather-chain alignment on the four frozen days."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "assets" / "block1"


def main() -> None:
    d = pd.read_csv(ROOT / "results" / "block1" / "gefs_p_ref" / "comparison.csv")
    farms = d["farm"].tolist()
    x = np.arange(len(farms))
    width = 0.2
    series = [
        ("our_ref_era5_rmse", "our P_ref (ERA5)", "#2f80ed"),
        ("our_ref_gefs_rmse", "our P_ref (GEFS)", "#27ae60"),
        ("their_ref_gefs_rmse", "their P_ref (GEFS)", "#f2994a"),
        ("their_best_model_rmse", "their best model", "#9aa5b1"),
    ]
    fig, ax = plt.subplots(figsize=(8.0, 3.3), constrained_layout=True)
    for k, (col, label, color) in enumerate(series):
        bars = ax.bar(x + (k - 1.5) * width, d[col], width, label=label, color=color)
        for bar, v in zip(bars, d[col]):
            ax.text(bar.get_x() + bar.get_width() / 2, v, f"{v:,.0f}",
                    ha="center", va="bottom", fontsize=7)
    ax.set_xticks(x)
    ax.set_xticklabels(farms)
    ax.set_ylabel("per-turbine RMSE (kW)")
    ax.set_title("Weather-chain alignment: 4 frozen days, 31-member GEFS", loc="left")
    ax.legend(frameon=False, fontsize=7)
    ax.grid(axis="y", alpha=0.3)
    ax.set_axisbelow(True)
    path = OUT / "fig05_gefs_align.png"
    fig.savefig(path, dpi=200)
    print(f"saved {path}")


if __name__ == "__main__":
    main()

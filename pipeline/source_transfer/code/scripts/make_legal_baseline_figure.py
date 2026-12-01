"""Figure: nowcast vs leak-free forecast baseline."""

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
    d = pd.read_csv(ROOT / "results" / "block1" / "baseline_legal_20261129" / "comparison.csv")
    x = np.arange(len(d))
    width = 0.2
    series = [
        ("nowcast_rmse", "nowcast (old)", "#eb5757"),
        ("legal_nolag_rmse", "legal, no lags", "#f2994a"),
        ("legal_lag_rmse", "legal, +lags", "#2f80ed"),
        ("phy_rmse", "P_phy (frozen)", "#9aa5b1"),
    ]
    fig, ax = plt.subplots(figsize=(8.0, 3.3), constrained_layout=True)
    for k, (col, label, color) in enumerate(series):
        bars = ax.bar(x + (k - 1.5) * width, d[col], width, label=label, color=color)
        for bar, v in zip(bars, d[col]):
            ax.text(bar.get_x() + bar.get_width() / 2, v, f"{v:,.0f}",
                    ha="center", va="bottom", fontsize=7)
    ax.set_xticks(x)
    ax.set_xticklabels(d["site"])
    ax.set_ylabel("RMSE (kW)")
    ax.set_title("Nowcast vs leak-free forecast baseline (test 2022+)", loc="left")
    ax.legend(frameon=False, fontsize=8)
    ax.grid(axis="y", alpha=0.3)
    ax.set_axisbelow(True)
    path = OUT / "fig07_baseline_legal.png"
    fig.savefig(path, dpi=200)
    print(f"saved {path}")


if __name__ == "__main__":
    main()

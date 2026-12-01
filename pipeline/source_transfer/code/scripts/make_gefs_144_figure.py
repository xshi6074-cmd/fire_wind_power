"""Figure: native 144x10min protocol, ours vs teammate."""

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
    d = pd.read_csv(ROOT / "results" / "block1" / "gefs_model_144_20261129" / "comparison.csv")
    x = np.arange(2)
    width = 0.2
    series = [
        ("ours_val_144", "ours 144x10min (Sep-Oct)", "#2f80ed"),
        ("theirs_base", "their CatBoost base", "#f2994a"),
        ("theirs_best", "their best FM", "#9aa5b1"),
        ("ours_test_144", "ours 144x10min (Nov-Dec)", "#27ae60"),
    ]
    fig, ax = plt.subplots(figsize=(8.2, 3.3), constrained_layout=True)
    for k, (col, label, color) in enumerate(series):
        bars = ax.bar(x + (k - 1.5) * width, d[col], width, label=label, color=color)
        for bar, v in zip(bars, d[col]):
            ax.text(bar.get_x() + bar.get_width() / 2, v, f"{v:,.0f}",
                    ha="center", va="bottom", fontsize=7)
    ax.set_xticks(x)
    ax.set_xticklabels(d["farm"])
    ax.set_ylabel("per-turbine RMSE (kW)")
    ax.set_title("Native 144x10min protocol: ours vs teammate", loc="left")
    ax.legend(frameon=False, fontsize=7)
    ax.grid(axis="y", alpha=0.3)
    ax.set_axisbelow(True)
    path = OUT / "fig09_gefs_144.png"
    fig.savefig(path, dpi=200)
    print(f"saved {path}")


if __name__ == "__main__":
    main()

"""Figure: four-day comparison of persistence, physical references, and the teammate's model."""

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
    d = pd.read_csv(ROOT / "results" / "block1" / "compare_frozen" / "comparison.csv")
    x = np.arange(2)
    width = 0.16
    colors = ["#9aa5b1", "#2f80ed", "#27ae60", "#f2994a", "#eb5757"]
    fig, ax = plt.subplots(figsize=(8.4, 3.3), constrained_layout=True)
    for k, (_, row) in enumerate(d.iterrows()):
        vals = [row["kelmarsh_rmse"], row["penmanshiel_rmse"]]
        bars = ax.bar(x + (k - 2) * width, vals, width, label=row["method"], color=colors[k])
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, v, f"{v:,.0f}",
                    ha="center", va="bottom", fontsize=6.5)
    ax.set_xticks(x)
    ax.set_xticklabels(["Kelmarsh", "Penmanshiel"])
    ax.set_ylabel("per-turbine RMSE (kW)")
    ax.set_title("Four frozen days: persistence vs physical reference vs their model", loc="left")
    ax.legend(frameon=False, fontsize=7, ncol=2)
    ax.grid(axis="y", alpha=0.3)
    ax.set_axisbelow(True)
    path = OUT / "fig06_frozen_compare.png"
    fig.savefig(path, dpi=200)
    print(f"saved {path}")


if __name__ == "__main__":
    main()

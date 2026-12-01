"""Figure: route-A alignment, our ERA5 physical reference vs teammate's GEFS reference."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "assets" / "block1"
ALIGN = ROOT / "results" / "block1" / "align_physical"

OURS = {
    "Kelmarsh": (416.1, 310.3),
    "Penmanshiel": (412.9, 318.8),
}
THEIRS_REF = {
    "Kelmarsh": (451.5, 334.7),
    "Penmanshiel": (591.2, 440.6),
}
THEIRS_BEST = {"Kelmarsh": 272.0, "Penmanshiel": 434.8}


def main() -> None:
    farms = ["Kelmarsh", "Penmanshiel"]
    x = np.arange(len(farms))
    width = 0.26
    fig, ax = plt.subplots(figsize=(7.2, 3.2), constrained_layout=True)
    series = [
        ("our P_ref (ERA5)", [OURS[f][0] for f in farms], "#2f80ed"),
        ("their P_ref (GEFS)", [THEIRS_REF[f][0] for f in farms], "#f2994a"),
        ("their best model", [THEIRS_BEST[f] for f in farms], "#9aa5b1"),
    ]
    for k, (label, vals, color) in enumerate(series):
        bars = ax.bar(x + (k - 1) * width, vals, width, label=label, color=color)
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, v, f"{v:,.0f}",
                    ha="center", va="bottom", fontsize=8)
    ax.set_xticks(x)
    ax.set_xticklabels(farms)
    ax.set_ylabel("per-turbine RMSE (kW)")
    ax.set_title("Route A alignment: 4 frozen days, manufacturer curve + density", loc="left")
    ax.legend(frameon=False, fontsize=8)
    ax.grid(axis="y", alpha=0.3)
    ax.set_axisbelow(True)
    path = OUT / "fig04_align_physical.png"
    fig.savefig(path, dpi=200)
    print(f"saved {path}")


if __name__ == "__main__":
    main()

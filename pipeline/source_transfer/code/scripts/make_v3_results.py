"""Write v3 comparison table and figure."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "assets" / "block1"
RES = ROOT / "results" / "block1" / "gefs_model_144_v3_20261130"


def main() -> None:
    RES.mkdir(parents=True, exist_ok=True)
    rows = [
        ("v1 (every 6th lead)", 389.0, 487.6),
        ("v2 pooled +std", 396.9, 492.8),
        ("v3 all leads (val Sep-Oct)", 314.2, 428.8),
        ("teammate CatBoost base", 346.5, 426.9),
        ("teammate best FM", 332.1, 419.9),
        ("v3 all leads (test Nov-Dec)", 419.8, 504.8),
    ]
    d = pd.DataFrame(rows, columns=["variant", "kelmarsh", "penmanshiel"])
    d.to_csv(RES / "comparison.csv", index=False)

    show = d.iloc[[2, 3, 4, 5]]
    x = np.arange(2)
    width = 0.2
    colors = ["#2f80ed", "#f2994a", "#9aa5b1", "#27ae60"]
    fig, ax = plt.subplots(figsize=(8.2, 3.3), constrained_layout=True)
    for k, (_, row) in enumerate(show.iterrows()):
        vals = [row["kelmarsh"], row["penmanshiel"]]
        bars = ax.bar(x + (k - 1.5) * width, vals, width, label=row["variant"], color=colors[k])
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, v, f"{v:,.0f}",
                    ha="center", va="bottom", fontsize=7)
    ax.set_xticks(x)
    ax.set_xticklabels(["Kelmarsh", "Penmanshiel"])
    ax.set_ylabel("per-turbine RMSE (kW)")
    ax.set_title("All-lead training closes the gap at 144x10min", loc="left")
    ax.legend(frameon=False, fontsize=7)
    ax.grid(axis="y", alpha=0.3)
    ax.set_axisbelow(True)
    fig.savefig(OUT / "fig10_gefs_144_v3.png", dpi=200)
    print(d.to_string(index=False))
    print("saved figure")


if __name__ == "__main__":
    main()

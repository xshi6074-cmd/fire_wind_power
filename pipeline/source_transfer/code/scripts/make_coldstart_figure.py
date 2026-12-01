"""Figure: cold-start comparison (Kelmarsh -> Penmanshiel)."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
FEATURES = ROOT / "data" / "features"
OUT = ROOT / "docs" / "assets" / "block1"

WARM_RMSE = 1058.2  # warm-start LGBM residual, docs/block1_baseline.md


def main() -> None:
    df = pd.read_csv(FEATURES / "_coldstart_metrics.csv")
    df = df.sort_values("rmse", ascending=True)
    colors = []
    for m in df["model"]:
        if m.startswith("A"):
            colors.append("#9aa5b1")
        elif m.startswith("B"):
            colors.append("#eb5757")
        elif m.startswith("C2"):
            colors.append("#2f80ed")
        elif m.startswith("C"):
            colors.append("#56ccf2")
        else:
            colors.append("#f2994a")

    fig, ax = plt.subplots(figsize=(7.2, 3.2), constrained_layout=True)
    bars = ax.barh(df["model"], df["rmse"], color=colors)
    for bar, v in zip(bars, df["rmse"]):
        ax.text(v, bar.get_y() + bar.get_height() / 2, f" {v:,.0f}",
                va="center", fontsize=8)
    ax.axvline(WARM_RMSE, color="black", ls="--", lw=1,
               label=f"warm start ({WARM_RMSE:,.0f} kW)")
    ax.set_xlim(0, float(df["rmse"].max()) * 1.12)
    ax.set_xlabel("RMSE (kW), test 2022–2023")
    ax.set_title("Cold start: Penmanshiel with 30 days, source Kelmarsh", loc="left")
    ax.grid(axis="x", alpha=0.3)
    ax.set_axisbelow(True)
    ax.legend(loc="lower right", frameon=False, fontsize=8)

    path = OUT / "fig02_coldstart_rmse.png"
    fig.savefig(path, dpi=200)
    print(f"saved {path}")


if __name__ == "__main__":
    main()

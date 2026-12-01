"""Summarise and plot GEFS cold-start results."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results" / "block1" / "coldstart_gefs"
OUT = ROOT / "docs" / "assets" / "block1"


def main() -> None:
    m = pd.read_csv(RES / "metrics.csv")
    g = m.groupby("line").agg(rmse_mean=("rmse", "mean"), rmse_std=("rmse", "std"),
                              mae_mean=("mae", "mean"), bias_mean=("bias", "mean")).round(1)
    g.to_csv(RES / "summary.csv")
    print(g.to_string())

    labels = {"A_Pphy_gefs": "A cold P_phy (GEFS)", "B_source": "B source zero-shot",
              "C_linear": "C + linear", "C2_finetune": "C2 + 30d finetune",
              "D_target30d": "D target 30d"}
    order = list(labels)
    s = g.loc[order]
    fig, ax = plt.subplots(figsize=(8.2, 3.3), constrained_layout=True)
    bars = ax.bar([labels[i] for i in order], s.rmse_mean, yerr=s.rmse_std,
                  color=["#9aa5b1", "#eb5757", "#f2994a", "#2f80ed", "#27ae60"], capsize=4)
    for b, v in zip(bars, s.rmse_mean):
        ax.text(b.get_x() + b.get_width() / 2, v, f"{v:,.0f}", ha="center", va="bottom", fontsize=8)
    ax.set_ylabel("RMSE (kW), mean ± std over W0-W3")
    ax.set_title("Cold start with GEFS weather", loc="left")
    ax.grid(axis="y", alpha=0.3)
    ax.set_axisbelow(True)
    ax.tick_params(axis="x", labelsize=8)
    fig.savefig(OUT / "fig12_coldstart_gefs.png", dpi=200)
    print("saved")


if __name__ == "__main__":
    main()

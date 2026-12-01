"""Aggregate cold-start multi-seed / no-P_phy ablation."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results" / "block1" / "coldstart_gefs"
OUT = ROOT / "docs" / "assets" / "block1"


def main() -> None:
    frames = [pd.read_csv(p) for p in sorted(RES.glob("metrics_seed*.csv"))]
    d = pd.concat(frames, ignore_index=True)
    g = d.groupby(["no_phy", "line"]).agg(rmse_mean=("rmse", "mean"), rmse_std=("rmse", "std"),
                                          mae_mean=("mae", "mean"), bias_mean=("bias", "mean")).round(1)
    g.to_csv(RES / "summary_grid.csv")
    print(g.to_string())

    lines = ["A_Pphy_gefs", "B_source", "C_linear", "C2_finetune", "D_target30d"]
    labels = ["A P_phy", "B source", "C linear", "C2 finetune", "D target30d"]
    with_phy = g.loc[(False, slice(None))].reindex(lines)
    no_phy = g.loc[(True, slice(None))].reindex(lines)

    x = np.arange(len(lines))
    width = 0.36
    fig, ax = plt.subplots(figsize=(8.6, 3.4), constrained_layout=True)
    ax.bar(x - width / 2, with_phy.rmse_mean, width, yerr=with_phy.rmse_std,
           label="with P_phy", color="#2f80ed", capsize=3)
    ax.bar(x + width / 2, no_phy.rmse_mean, width, yerr=no_phy.rmse_std,
           label="no P_phy", color="#f2994a", capsize=3)
    for i, (a, b) in enumerate(zip(with_phy.rmse_mean, no_phy.rmse_mean)):
        ax.text(i - width / 2, a, f"{a:,.0f}", ha="center", va="bottom", fontsize=7)
        ax.text(i + width / 2, b, f"{b:,.0f}", ha="center", va="bottom", fontsize=7)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylabel("RMSE (kW), mean ± std over seeds/windows")
    ax.set_title("Cold start (GEFS): P_phy ablation, 3 seeds x 4 windows", loc="left")
    ax.legend(frameon=False, fontsize=8)
    ax.grid(axis="y", alpha=0.3)
    ax.set_axisbelow(True)
    fig.savefig(OUT / "fig13_coldstart_ablation.png", dpi=200)
    print("saved")


if __name__ == "__main__":
    main()

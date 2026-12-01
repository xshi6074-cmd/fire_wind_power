"""Aggregate cold-start grid: with P_phy / no P_phy / residual."""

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
    d = pd.concat([pd.read_csv(p) for p in sorted(RES.glob("metrics_seed*.csv"))], ignore_index=True)
    d["variant"] = np.where(d.residual, "resid", np.where(d.no_phy, "nophy", "with"))
    g = d.groupby(["variant", "line"]).agg(rmse_mean=("rmse", "mean"), rmse_std=("rmse", "std"),
                                          mae_mean=("mae", "mean"), bias_mean=("bias", "mean")).round(1)
    g.to_csv(RES / "summary_grid.csv")
    print(g.to_string())

    lines = ["A_Pphy_gefs", "B_source", "C_linear", "C2_finetune", "D_target30d"]
    labels = ["A P_phy", "B source", "C linear", "C2 finetune", "D target30d"]
    names = {"with": "with P_phy", "nophy": "no P_phy", "resid": "residual P_phy"}
    x = np.arange(len(lines))
    width = 0.26
    fig, ax = plt.subplots(figsize=(9.0, 3.4), constrained_layout=True)
    colors = {"with": "#2f80ed", "nophy": "#f2994a", "resid": "#27ae60"}
    for k, v in enumerate(["with", "nophy", "resid"]):
        vals = [g.loc[(v, l), "rmse_mean"] if (v, l) in g.index else np.nan for l in lines]
        errs = [g.loc[(v, l), "rmse_std"] if (v, l) in g.index else 0 for l in lines]
        bars = ax.bar(x + (k - 1) * width, vals, width, yerr=errs, label=names[v],
                      color=colors[v], capsize=3)
        for b, val in zip(bars, vals):
            if np.isfinite(val):
                ax.text(b.get_x() + b.get_width() / 2, val, f"{val:,.0f}",
                        ha="center", va="bottom", fontsize=6.5)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylabel("RMSE (kW), mean ± std over seeds/windows")
    ax.set_title("Cold start (GEFS, curves refit in GEFS domain)", loc="left")
    ax.legend(frameon=False, fontsize=8)
    ax.grid(axis="y", alpha=0.3)
    ax.set_axisbelow(True)
    fig.savefig(OUT / "fig14_coldstart_residual.png", dpi=200)
    print("saved")


if __name__ == "__main__":
    main()

"""Aggregate cold-start grid: with / no P_phy / residual / wake."""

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
    frames = []
    for p in sorted(RES.glob("metrics_seed*.csv")):
        d = pd.read_csv(p)
        if "_wake" in p.name:
            d["variant"] = "wake"
        elif "_resid" in p.name:
            d["variant"] = "resid"
        elif "_nophy" in p.name:
            d["variant"] = "nophy"
        else:
            d["variant"] = "with"
        frames.append(d)
    d = pd.concat(frames, ignore_index=True)
    g = d.groupby(["variant", "line"]).agg(rmse_mean=("rmse", "mean"), rmse_std=("rmse", "std"),
                                          mae_mean=("mae", "mean"), bias_mean=("bias", "mean")).round(1)
    g.to_csv(RES / "summary_grid.csv")
    print(g.to_string())

    lines = ["A_Pphy_gefs", "B_source", "C_linear", "C2_finetune", "D_target30d"]
    labels = ["A P_phy", "B source", "C linear", "C2 finetune", "D target30d"]
    names = {"with": "with P_phy", "nophy": "no P_phy", "resid": "residual", "wake": "P_phy + wake"}
    x = np.arange(len(lines))
    width = 0.2
    fig, ax = plt.subplots(figsize=(9.4, 3.4), constrained_layout=True)
    colors = {"with": "#2f80ed", "nophy": "#f2994a", "resid": "#27ae60", "wake": "#9b51e0"}
    for k, v in enumerate(names):
        vals = [g.loc[(v, l), "rmse_mean"] if (v, l) in g.index else np.nan for l in lines]
        errs = [g.loc[(v, l), "rmse_std"] if (v, l) in g.index else 0 for l in lines]
        bars = ax.bar(x + (k - 1.5) * width, vals, width, yerr=errs, label=names[v],
                      color=colors[v], capsize=2)
        for b, val in zip(bars, vals):
            if np.isfinite(val):
                ax.text(b.get_x() + b.get_width() / 2, val, f"{val:,.0f}",
                        ha="center", va="bottom", fontsize=6)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=8)
    ax.set_ylabel("RMSE (kW), mean ± std over seeds/windows")
    ax.set_title("Cold start (GEFS): P_phy variants and wake table", loc="left")
    ax.legend(frameon=False, fontsize=7)
    ax.grid(axis="y", alpha=0.3)
    ax.set_axisbelow(True)
    fig.savefig(OUT / "fig15_coldstart_wake.png", dpi=200)
    print("saved")


if __name__ == "__main__":
    main()

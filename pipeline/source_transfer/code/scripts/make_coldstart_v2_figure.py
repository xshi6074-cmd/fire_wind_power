"""Figure: cold-start v2, mean RMSE across W0-W3 with spread."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "assets" / "block1"
RES = ROOT / "results" / "block1" / "coldstart_v2"


def main() -> None:
    s = pd.read_csv(RES / "summary.csv", index_col=0)
    labels = {
        "A_Pphy": "A cold P_phy",
        "B_source": "B source zero-shot",
        "C_linear": "C + linear calib",
        "C2_finetune": "C2 + 30d finetune",
        "D_target30d": "D target 30d",
    }
    order = list(labels)
    s = s.loc[order]
    fig, ax = plt.subplots(figsize=(8.2, 3.3), constrained_layout=True)
    bars = ax.bar([labels[i] for i in order], s["rmse_mean"], yerr=s["rmse_std"],
                  color=["#9aa5b1", "#eb5757", "#f2994a", "#2f80ed", "#27ae60"],
                  capsize=4)
    for bar, v in zip(bars, s["rmse_mean"]):
        ax.text(bar.get_x() + bar.get_width() / 2, v, f"{v:,.0f}",
                ha="center", va="bottom", fontsize=8)
    ax.set_ylabel("RMSE (kW), mean ± std over W0-W3")
    ax.set_title("Cold start v2: leak-free P_phy, four windows", loc="left")
    ax.grid(axis="y", alpha=0.3)
    ax.set_axisbelow(True)
    ax.tick_params(axis="x", labelsize=8)
    fig.savefig(OUT / "fig11_coldstart_v2.png", dpi=200)
    print("saved")


if __name__ == "__main__":
    main()

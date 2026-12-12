"""Weather-feature vs future-wind correlation figure (K/P, H=1/4/24h)."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

OUT = Path("data/physical")
PIV = pd.read_csv(OUT / "weather_corr_matrix.csv", index_col=0)
ORDER = ["center", "grid", "spread", "span", "change", "along", "across"]
LABELS = {
    "center": "中心点风速",
    "grid": "9×9 区域平均",
    "spread": "集合标准差",
    "span": "P90−P10",
    "change": "未来3h变化σ",
    "along": "顺风梯度",
    "across": "横风梯度",
}
PIV = PIV.loc[ORDER]

plt.rcParams.update({
    "font.sans-serif": ["Microsoft YaHei", "SimHei"],
    "axes.unicode_minus": False,
    "font.size": 10,
})

fig, ax = plt.subplots(1, 2, figsize=(12.2, 5.2), gridspec_kw={"width_ratios": [1.35, 1]})

# A: heatmap, 7 features x 6 (farm x horizon)
im = ax[0].imshow(PIV.values, cmap="RdBu_r", vmin=-0.45, vmax=1.0, aspect="auto")
ax[0].set_xticks(range(6))
ax[0].set_xticklabels(["K 1h", "K 4h", "K 24h", "P 1h", "P 4h", "P 24h"])
ax[0].set_yticks(range(len(ORDER)))
ax[0].set_yticklabels([LABELS[f] for f in ORDER])
for i in range(len(ORDER)):
    for j in range(6):
        v = PIV.values[i, j]
        ax[0].text(j, i, f"{v:.2f}", ha="center", va="center",
                   color="white" if abs(v) > 0.55 else "black", fontsize=9)
ax[0].set_title("A. 相关系数矩阵（天气特征 vs 未来风速）", fontsize=11)
ax[0].set_xlabel("场站 × 预测时长")

# B: H=24 grouped bars
h24 = PIV[["Kel_H24", "Pen_H24"]]
y = np.arange(len(ORDER))
h = 0.36
ax[1].barh(y - h / 2, h24["Kel_H24"], height=h, color="#2b6cb0", label="Kelmarsh")
ax[1].barh(y + h / 2, h24["Pen_H24"], height=h, color="#dd6b20", label="Penmanshiel")
ax[1].axvline(0, color="black", lw=0.8)
ax[1].set_yticks(y)
ax[1].set_yticklabels([LABELS[f] for f in ORDER])
ax[1].invert_yaxis()
ax[1].set_xlim(-0.35, 0.95)
ax[1].set_xlabel("Pearson r（H=24h）")
ax[1].set_title("B. 24h 预测：中心风速是主信号", fontsize=11)
ax[1].grid(axis="x", alpha=0.25)
ax[1].legend(fontsize=9, loc="lower right")
for i, (k, p) in enumerate(zip(h24["Kel_H24"], h24["Pen_H24"])):
    ax[1].text(k + (0.015 if k >= 0 else -0.015), i - h / 2, f"{k:.2f}",
               va="center", ha="left" if k >= 0 else "right", fontsize=8)
    ax[1].text(p + (0.015 if p >= 0 else -0.015), i + h / 2, f"{p:.2f}",
               va="center", ha="left" if p >= 0 else "right", fontsize=8)

fig.suptitle("GEFS 天气特征与未来风速的相关性（2023 Sep–Oct）", fontsize=13)
fig.colorbar(im, ax=ax[0], shrink=0.85, label="Pearson r")
fig.tight_layout()
for ext in ("png", "svg"):
    fig.savefig(OUT / f"fig_weather_corr.{ext}", dpi=220, bbox_inches="tight")
print("saved", OUT / "fig_weather_corr.png")

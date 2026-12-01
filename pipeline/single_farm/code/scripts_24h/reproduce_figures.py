# -*- coding: utf-8 -*-
"""Reproduce the 4 main result figures from the FINAL tables only.

Data sources (same directory as this script, no server/model access, no
training):
- wind_results.csv                 46 formal wind rows (40 tuned cells +
                                   6 frozen cache rows; RMSE m/s)
- power_common_key_results.csv     224 formal power rows (14 series x 8
                                   cells x 2 farms; farm-total RMSE kW on
                                   the common finite key set)

Usage:
    python reproduce_figures.py [--data-dir DIR] [--output-dir DIR]

Defaults: --data-dir = the script's own directory,
          --output-dir = <data-dir>/reproduced_figures

Outputs (4 files): fig_wind_rmse_1h.png, fig_wind_rmse_4h.png,
fig_power_rmse_1h.png, fig_power_rmse_4h.png

Figure policy: wind keeps an all-model overview panel plus an FM-only zoom
panel (the October adapter's large D7 error otherwise compresses the FM
differences); frozen models are drawn as horizontal reference lines at
their cached value for the SAME horizon H. Power shows the representative
FM routes A/B (Chronos2-LoRA and TFM2.5-LoRA), the exp1 backprop arms
(marked 回传 in the legend) and the NWP->D-fit-curve base; the legend sits
outside the axes. Table values are never modified.
"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

plt.rcParams["font.family"] = ["Microsoft YaHei", "DejaVu Sans"]
plt.rcParams["axes.unicode_minus"] = False

FARMS = [("Kelmarsh", "kelmarsh_rmse_ms"), ("Penmanshiel", "penmanshiel_rmse_ms")]
FM_STYLE = {
    "Chronos2 QKVO-LoRA": ("Chronos2 LoRA", "#1f77b4", "o"),
    "TimesFM2.5 QKVO-LoRA": ("TFM2.5 LoRA", "#ff7f0e", "o"),
    "TimesFM3 QKVO-LoRA": ("TFM3 QKVO-LoRA", "#2ca02c", "o"),
    "TimesFM3 输出头-LoRA": ("TFM3 head-LoRA", "#2ca02c", "^"),
}
FROZEN_STYLE = {
    "Chronos2 冻结": ("Chronos2 frozen", "#1f77b4"),
    "TimesFM2.5 冻结": ("TFM2.5 frozen", "#ff7f0e"),
    "TimesFM3 冻结": ("TFM3 frozen", "#2ca02c"),
}
OCT = ("十月单点GEFS适配版(从头训练)", "Oct GEFS adapter", "#9467bd")


def wind_fig(w, H, hlab, out):
    sub = w[w.H_points == H]
    fig, axes = plt.subplots(2, 2, figsize=(11.5, 7.6), sharex=True)
    for col, (farm, vcol) in enumerate(FARMS):
        ax = axes[0][col]
        for model, (lab, color, mk) in FM_STYLE.items():
            d = sub[sub.model == model].sort_values("D")
            if len(d):
                ax.plot(d.D, d[vcol], marker=mk, color=color, label=lab,
                        ms=5, lw=1.4)
        oct_row = sub[sub.model == OCT[0]].sort_values("D")
        if len(oct_row):
            ax.plot(oct_row.D, oct_row[vcol], marker="o", color=OCT[2],
                    label=OCT[1], ms=5, lw=1.4)
        for model, (lab, color) in FROZEN_STYLE.items():
            fr = sub[sub.model == model]
            if len(fr):
                ax.axhline(float(fr[vcol].iloc[0]), color=color, ls="--",
                           lw=1.0, alpha=0.7,
                           label=f"{lab} (cache)")
        ax.set_xscale("log"); ax.set_xticks([7, 14, 30, 90])
        ax.set_xticklabels(["7", "14", "30", "90"])
        ax.set_ylabel("RMSE (m/s)")
        ax.set_title(f"{farm} · 未来{hlab} · 全模型概览")
        ax.grid(alpha=0.3)

        axz = axes[1][col]
        fm_models = list(FM_STYLE) + list(FROZEN_STYLE)
        fm_sub = sub[sub.model.isin(fm_models)]
        for model, (lab, color, mk) in FM_STYLE.items():
            d = sub[sub.model == model].sort_values("D")
            if len(d):
                axz.plot(d.D, d[vcol], marker=mk, color=color, label=lab,
                         ms=5, lw=1.4)
        for model, (lab, color) in FROZEN_STYLE.items():
            fr = sub[sub.model == model]
            if len(fr):
                axz.axhline(float(fr[vcol].iloc[0]), color=color, ls="--",
                            lw=1.0, alpha=0.7, label=f"{lab} (cache)")
        lo, hi = float(fm_sub[vcol].min()), float(fm_sub[vcol].max())
        pad = max((hi - lo) * 0.15, 1e-4)
        axz.set_ylim(lo - pad, hi + pad)
        axz.set_xscale("log"); axz.set_xticks([7, 14, 30, 90])
        axz.set_xticklabels(["7", "14", "30", "90"])
        axz.set_xlabel("冷启动训练可用天数 D")
        axz.set_ylabel("RMSE (m/s)")
        axz.set_title(f"{farm} · 未来{hlab} · FM 局部放大(冻结为水平参考线)")
        axz.grid(alpha=0.3)
    handles, labels = [], []
    for axx in axes.flat:
        h, l = axx.get_legend_handles_labels()
        for hh, ll in zip(h, l):
            if ll not in labels:
                handles.append(hh)
                labels.append(ll)
    fig.legend(handles, labels, fontsize=8, loc="center right",
               bbox_to_anchor=(1.0, 0.5))
    fig.suptitle(f"冷启动风速 RMSE(报告集 24,775 窗 lead<{hlab},"
                 "原 float64 标签;冻结与 D 无关按缓存画水平线)")
    fig.tight_layout(rect=(0, 0, 0.86, 1))
    fig.savefig(out / f"fig_wind_rmse_{hlab}.png", dpi=150)
    plt.close(fig)


POWER_SHOW = {
    "powerA__chronos2_lora": ("A: Chronos2-LoRA 风→映射", "#1f77b4", "o"),
    "powerB__chronos2_lora": ("B: Chronos2-LoRA 场总残差", "#ff7f0e", "s"),
    "powerA__timesfm25_lora": ("A: TFM2.5-LoRA 风→映射", "#17becf", "o"),
    "powerB__timesfm25_lora": ("B: TFM2.5-LoRA 场总残差", "#d62728", "s"),
    "exp1__power_direct__backprop": ("exp1: 逐机直接功率(回传)", "#2ca02c", "^"),
    "exp1__power_residual__backprop": ("exp1: 逐机功率残差(回传)", "#9467bd", "^"),
    "powerB_base": ("base: NWP→D内分箱曲线", "#7f7f7f", "x"),
}


POWER_EXTRA = {
    "powerB__october_sp": ("简化GRU整场残差(探索,无权重存档)",
                           "#8c564b", "d", "--"),
}


def power_fig(c, H, hlab, out):
    show = dict(POWER_SHOW)
    for k, v in POWER_EXTRA.items():
        if k in set(c.series):
            show[k] = v
    n_series = len(show)  # series actually drawn
    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.8), sharex=True)
    for ax, farm in ((axes[0], "Kelmarsh"), (axes[1], "Penmanshiel")):
        for s, (lab, color, mk) in POWER_SHOW.items():
            d = c[(c.series == s) & (c.farm == farm) & (c.H == H)] \
                .sort_values("D")
            if len(d):
                ax.plot(d.D, d.rmse_kw_common, marker=mk, color=color,
                        label=lab, ms=5, lw=1.4)
        ax.set_xscale("log"); ax.set_xticks([7, 14, 30, 90])
        ax.set_xticklabels(["7", "14", "30", "90"])
        ax.set_xlabel("冷启动训练可用天数 D")
        ax.set_ylabel("场总功率 RMSE (kW)")
        ax.set_title(f"{farm} · 未来{hlab}")
        ax.grid(alpha=0.3)
    handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(handles, labels, fontsize=8, loc="center right",
               bbox_to_anchor=(1.0, 0.5))
    fig.suptitle(f"场总功率 RMSE(共同有限键集,本图 {n_series} 条序列,"
                 f"完整场 mask,lead<{hlab})")
    fig.tight_layout(rect=(0, 0, 0.80, 1))
    fig.savefig(out / f"fig_power_rmse_{hlab}.png", dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--data-dir", default=str(Path(__file__).resolve().parent))
    ap.add_argument("--output-dir", default=None)
    ap.add_argument("--power-csv", default=None,
                    help="power table (default formal 224; pass the 240-row "
                         "exploration csv for the full 15-series overview)")
    args = ap.parse_args()
    data = Path(args.data_dir)
    out = Path(args.output_dir) if args.output_dir else data / "reproduced_figures"
    out.mkdir(parents=True, exist_ok=True)
    w = pd.read_csv(data / "wind_results.csv")
    c = pd.read_csv(args.power_csv or
                    (data / "power_common_key_results.csv"))
    c["D"] = c.cell.str.extract(r"D(\d+)_").astype(int)
    c["H"] = c.cell.str.extract(r"_H(\d+)").astype(int)
    for H, hlab in ((6, "1h"), (24, "4h")):
        wind_fig(w, H, hlab, out)
        power_fig(c, H, hlab, out)
    for f in sorted(out.glob("fig_*.png")):
        print(f"{f.name} {f.stat().st_size} bytes")


if __name__ == "__main__":
    main()

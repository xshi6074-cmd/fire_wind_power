"""Summarize the kp_fm_lora full-validation results into metrics.csv + main figure.

Reads the external score jsons (18 model targets) and baseline score jsons
(4 same-mask references) produced by `fm_finetune` full_eval / cpu_verify,
and writes a compact long-format CSV plus the 3-block x 2-farm main figure.
It only reshapes already-scored results; no metric is recomputed here.

Usage (FlyGCL or any machine with the external results at hand):
    python -m fm_finetune.summarize_full_eval \
        --scores-dir  /path/to/full_eval/scores \
        --baselines-dir /path/to/full_eval/baselines \
        --out-dir     parts/wind_prediction/results/kp_fm_lora_20261127
"""
import argparse
import csv
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BLOCKS = ["W_DIRECT", "W_NWP_ERROR", "P_BASE_RESIDUAL"]
BASES = ["timesfm25", "chronos2"]
ARMS = ["frozen", "attn_qkvo", "out_proj"]
FARMS = ["Kelmarsh", "Penmanshiel"]
RATED_KW = 2050.0

BASELINE_FILES = {
    "baseline__nwp_only": "W_NWP_ERROR",
    "baseline__wind_persistence": "W_DIRECT",
    "baseline__wind_day_ahead": "W_DIRECT",
    "baseline__power_base_only": "P_BASE_RESIDUAL",
}
ARM_STYLE = {"frozen": "#9e9e9e", "attn_qkvo": "#1f77b4", "out_proj": "#ff7f0e"}


def model_targets(scores_dir):
    out = []
    for block in BLOCKS:
        for base in BASES:
            out.append((f"frozen__{block}__{base}", block, base, "frozen"))
            for arm in ("attn_qkvo", "out_proj"):
                out.append((f"{block}__{base}__{arm}", block, base, arm))
    return out


def unit_of(block):
    return "kW" if block.startswith("P_") else "m/s"


def rows_from_score(target, kind, block, base, arm, sc):
    rows = []
    is_power = block.startswith("P_")
    for farm in FARMS:
        f = sc["farms"][farm]
        rows.append({"target": target, "kind": kind, "block": block,
                     "base": base, "arm": arm, "farm": farm, "turbine": "ALL",
                     "band": "all", "n_points": sum(t["n_points"] for t in f["turbines"].values()),
                     "rmse": f["overall"]["rmse"], "mae": f["overall"]["mae"],
                     "nrmse": f["overall"]["rmse"] / RATED_KW if is_power else ""})
        for turbine, t in f["turbines"].items():
            entry = {"target": target, "kind": kind, "block": block,
                     "base": base, "arm": arm, "farm": farm, "turbine": turbine,
                     "band": "all", "n_points": t["n_points"],
                     "rmse": t["rmse"], "mae": t["mae"],
                     "nrmse": t["rmse"] / RATED_KW if is_power else ""}
            rows.append(entry)
            for band, b in t["bands"].items():
                rows.append({"target": target, "kind": kind, "block": block,
                             "base": base, "arm": arm, "farm": farm,
                             "turbine": turbine, "band": band,
                             "n_points": b["n_points"], "rmse": b["rmse"],
                             "mae": b["mae"],
                             "nrmse": b["rmse"] / RATED_KW if is_power else ""})
    for row in rows:
        row["unit"] = unit_of(block)
    return rows


def collect(scores_dir, baselines_dir):
    rows, overall = [], {}
    for target, block, base, arm in model_targets(scores_dir):
        sc = json.loads((scores_dir / f"{target}.json").read_text())["restored"]
        kind = "frozen" if arm == "frozen" else "lora"
        rows.extend(rows_from_score(target, kind, block, base, arm, sc))
        overall[target] = {farm: sc["farms"][farm]["overall"]["rmse"]
                           for farm in FARMS}
    for name, block in BASELINE_FILES.items():
        sc = json.loads((baselines_dir / f"{name}.json").read_text())
        rows.extend(rows_from_score(name, "baseline", block, "", "", sc))
        overall[name] = {farm: sc["farms"][farm]["overall"]["rmse"]
                         for farm in FARMS}
    return rows, overall


def write_csv(rows, path):
    cols = ["target", "kind", "block", "base", "arm", "farm", "turbine",
            "band", "n_points", "unit", "rmse", "mae", "nrmse"]
    with path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)


def make_figure(overall, path):
    fig, axes = plt.subplots(3, 2, figsize=(11, 10))
    for i, block in enumerate(BLOCKS):
        unit = unit_of(block)
        for j, farm in enumerate(FARMS):
            ax = axes[i][j]
            top = 0.0
            for k, base in enumerate(BASES):
                for m, arm in enumerate(ARMS):
                    target = (f"frozen__{block}__{base}" if arm == "frozen"
                              else f"{block}__{base}__{arm}")
                    v = overall[target][farm]
                    top = max(top, v)
                    x = k + (m - 1) * 0.27
                    ax.bar(x, v, width=0.25, color=ARM_STYLE[arm], hatch=["", "//", ".."][m],
                           edgecolor="black", linewidth=0.4,
                           label=arm if (i == 0 and j == 0 and k == 0) else None)
                    ax.text(x, v, f"{v:.2f}" if unit == "m/s" else f"{v:.0f}",
                            ha="center", va="bottom", fontsize=6.5)
            if block in ("W_DIRECT", "W_NWP_ERROR"):
                ref = overall["baseline__nwp_only"][farm]
                top = max(top, ref)
                ax.axhline(ref, color="#d62728", linestyle="--", linewidth=1.2,
                           label="NWP / power base" if (i == 0 and j == 0) else None)
                ax.text(-0.55, ref, f"NWP {ref:.2f}", color="#d62728",
                        fontsize=7, va="bottom", ha="left")
            if block == "P_BASE_RESIDUAL":
                ref = overall["baseline__power_base_only"][farm]
                top = max(top, ref)
                ax.axhline(ref, color="#d62728", linestyle="--", linewidth=1.2,
                           label="power base only" if (i == 0 and j == 0) else None)
                ax.text(-0.55, ref, f"base {ref:.0f}", color="#d62728",
                        fontsize=7, va="bottom", ha="left")
            ax.set_xticks([0, 1])
            ax.set_xticklabels(BASES)
            ax.set_title(f"{block} — {farm}", fontsize=10)
            if j == 0:
                ax.set_ylabel(f"RMSE ({unit})")
            ax.set_xlim(-0.6, 1.6)
            ax.set_ylim(0, top * 1.15)
            ax.grid(axis="y", alpha=0.3)
    for j in range(2):
        wind_top = max(axes[0][j].get_ylim()[1], axes[1][j].get_ylim()[1])
        axes[0][j].set_ylim(0, wind_top)
        axes[1][j].set_ylim(0, wind_top)
    handles, labels = axes[0][0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=4, frameon=False,
               bbox_to_anchor=(0.5, 0.965))
    fig.suptitle("kp_fm_lora_20261127: full common validation (24,775 windows, "
                 "Sep–Oct), per-farm equal-weight RMSE — lower is better",
                 fontsize=11, y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.945))
    fig.savefig(path, dpi=160)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scores-dir", type=Path, required=True)
    ap.add_argument("--baselines-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--figure-name", default="kp_fm_lora_main.png")
    args = ap.parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    rows, overall = collect(args.scores_dir, args.baselines_dir)
    csv_path = args.out_dir / "metrics.csv"
    write_csv(rows, csv_path)
    fig_path = args.out_dir / args.figure_name
    make_figure(overall, fig_path)
    print(f"rows={len(rows)} -> {csv_path}")
    print(f"figure -> {fig_path}")


if __name__ == "__main__":
    main()

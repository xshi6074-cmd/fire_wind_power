"""Authoritative scoring entry for the K&P base-fit stage (xlsx protocol).

Wind: RMSE/MAE in m/s. Power: nRMSE (per-turbine RMSE / rated_power) and MAE
in kW. Scores are computed per turbine, then averaged with equal weight inside
each farm; farms are reported separately. Lead bins (0,1]/(1,6]/(6,12]/(12,24]h
plus "all". Common-mask panel: only (origin, valid_time, turbine) cells where
the label and every method of the target have valid predictions, so methods
are compared on identical denominators. Usage:

    python -m kp_basefit.score <predictions.parquet> <out_dir> [config.json]
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from .common import lead_bins, load_config, md5_of

KEY = ["farm", "turbine", "origin", "valid_time"]


def add_lead_bins(cfg: dict, frame: pd.DataFrame) -> pd.DataFrame:
    bins = lead_bins(cfg)
    edges = [b[0] for b in bins] + [bins[-1][1]]
    labels = [f"({lo:g},{hi:g}]" for lo, hi in bins]
    out = frame.copy()
    out["lead_bin"] = pd.cut(out.lead_hours, bins=edges, labels=labels,
                             include_lowest=False).astype(str)
    overall = out.copy()
    overall["lead_bin"] = "all"
    return pd.concat([out, overall], ignore_index=True)


def per_turbine_metrics(frame: pd.DataFrame, target: str) -> pd.DataFrame:
    grp = frame.groupby(["farm", "turbine", "lead_bin"], observed=True)
    agg = grp.apply(lambda g: pd.Series({
        "n": len(g),
        "rmse": float(np.sqrt(np.mean((g.pred - g.obs) ** 2))),
        "mae": float(np.mean(np.abs(g.pred - g.obs))),
        "rated_power_kw": g.rated_power_kw.iloc[0],
    }), include_groups=False).reset_index()
    agg["nrmse"] = np.where(target == "power",
                            agg.rmse / agg.rated_power_kw, np.nan)
    return agg


def farm_aggregate(turbine_metrics: pd.DataFrame) -> pd.DataFrame:
    return turbine_metrics.groupby(["farm", "lead_bin"], observed=True).agg(
        n_turbines=("turbine", "nunique"), n=("n", "sum"),
        rmse=("rmse", "mean"), mae=("mae", "mean"),
        nrmse=("nrmse", "mean")).reset_index()


def compute_all(cfg: dict, raw: pd.DataFrame) -> tuple[dict, pd.DataFrame, pd.DataFrame]:
    """Score a long-format prediction frame. Returns (json_dict, turbine_table,
    farm_table)."""
    out = {"denominators": {}, "farm_metrics": {}}
    turbine_rows, farm_rows = [], []
    for target, tgt in raw.groupby("target"):
        for method, grp in tgt.groupby("method"):
            scorable = int((grp.label_valid & grp.pred.notna()).sum())
            out["denominators"][f"{target}/{method}"] = {
                "rows_total": int(len(grp)),
                "label_valid": int(grp.label_valid.sum()),
                "pred_valid": int(grp.pred.notna().sum()),
                "scorable": scorable,
                "failure_rate": float(1 - scorable / len(grp)),
            }
        valid = tgt.loc[tgt.label_valid & tgt.pred.notna()]
        valid = add_lead_bins(cfg, valid)
        counts = valid.loc[valid.lead_bin == "all"].groupby(KEY)["method"].nunique()
        common_cells = counts[counts == tgt.method.nunique()].index
        is_common = valid.set_index(KEY).index.isin(common_cells)
        masks = {"own_mask": valid, "common_mask": valid.loc[is_common]}
        for mask_name, masked in masks.items():
            for method, grp in masked.groupby("method"):
                long = per_turbine_metrics(grp, target)
                long.insert(0, "mask", mask_name)
                long.insert(0, "method", method)
                long.insert(0, "target", target)
                turbine_rows.append(long)
                farm = farm_aggregate(long)
                farm.insert(0, "mask", mask_name)
                farm.insert(0, "method", method)
                farm.insert(0, "target", target)
                farm_rows.append(farm)
                key = f"{target}/{method}"
                out["farm_metrics"].setdefault(key, {})[mask_name] = {
                    "farm": farm.to_dict("records")}
    return out, pd.concat(turbine_rows, ignore_index=True), pd.concat(farm_rows, ignore_index=True)


def write_outputs(cfg: dict, pred_path: str | Path, out_dir: str | Path) -> dict:
    pred = pd.read_parquet(pred_path)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    result, turbine_table, farm_table = compute_all(cfg, pred)
    result["pred_path"] = str(pred_path)
    result["pred_md5"] = md5_of(pred_path)
    turbine_table.to_csv(out / "metrics_turbine.csv", index=False)
    farm_table.to_csv(out / "metrics_farm.csv", index=False)
    with open(out / "metrics.json", "w", encoding="utf-8") as fh:
        json.dump(result, fh, indent=1, default=str)
    return result


if __name__ == "__main__":
    cfg = load_config(sys.argv[3] if len(sys.argv) > 3 else None)
    write_outputs(cfg, sys.argv[1], sys.argv[2])

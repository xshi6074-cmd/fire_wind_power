"""Validation-set CPU baselines in scoring long format.

Power: CatBoost base (frozen Jan-Aug fit), persistence (last completed SCADA
interval strictly before origin, i.e. timestamp origin-10min under the
start-label assumption), previous-day-same-time (value at valid_time-24h).
Wind: raw NWP ensemble mean B_W, persistence, previous-day-same-time.
Only origins whose full 24h window lies inside the validation partition.
"""
from __future__ import annotations

import json
import time

import numpy as np
import pandas as pd

from .common import (FARMS, load_config, load_statics, md5_of, stage_dir)
from .train_base import build_labels_long

BASE_COLS = ["target", "method", "farm", "turbine", "origin", "valid_time",
             "lead_hours", "pred", "obs", "rated_power_kw", "label_valid"]


def val_frame(cfg: dict, farm: str, labels: pd.DataFrame,
              statics: pd.DataFrame) -> pd.DataFrame:
    feat = pd.read_parquet(stage_dir(cfg, "features") / f"{farm}.parquet")
    feat = feat.loc[feat.partition == "val"]
    lab = labels.loc[labels.farm == farm,
                     ["valid_time", "turbine", "power_kw", "wind_speed_ms"]]
    merged = feat.merge(lab, on="valid_time", how="left", validate="m:m")
    merged["farm"] = farm
    return merged.merge(statics.drop(columns=["farm"]), on="turbine",
                        how="left", validate="m:1")


def reference_values(labels: pd.DataFrame, farm: str, variable: str,
                     keys: pd.DataFrame, key_col: str) -> pd.Series:
    """Look up observed `variable` at arbitrary timestamps per turbine."""
    ref = labels.loc[labels.farm == farm, ["valid_time", "turbine", variable]]
    ref = ref.rename(columns={"valid_time": key_col, variable: "ref_value"})
    out = keys.merge(ref, on=[key_col, "turbine"], how="left", validate="m:1")
    return out.ref_value


def method_frame(cfg: dict, base: pd.DataFrame, target: str, method: str,
                 pred: pd.Series, obs: pd.Series) -> pd.DataFrame:
    out = base[["farm", "turbine", "origin", "valid_time", "lead_hours",
                "rated_power_kw"]].copy()
    out.insert(0, "target", target)
    out.insert(1, "method", method)
    out["pred"] = pred.to_numpy(dtype=np.float64)
    out["obs"] = obs.to_numpy(dtype=np.float64)
    out["label_valid"] = out.obs.notna()
    return out[BASE_COLS]


def main(config_path: str | None = None) -> dict:
    cfg = load_config(config_path)
    started = time.time()
    statics = load_statics(cfg)
    labels = build_labels_long(cfg)
    from catboost import CatBoostRegressor
    model = CatBoostRegressor().load_model(str(stage_dir(cfg, "models") / "base_final.cbm"))
    frames, manifest = [], {"methods": {}, "wall_seconds": None}
    step = pd.Timedelta(minutes=cfg["step_minutes"])
    day = pd.Timedelta(hours=24)
    for farm in FARMS:
        base = val_frame(cfg, farm, labels, statics)
        keys_pers = base[["turbine"]].copy()
        keys_pers["ref_time"] = base.origin - step
        keys_prev = base[["turbine"]].copy()
        keys_prev["ref_time"] = base.valid_time - day
        preds = {
            ("power", "base_catboost"): pd.Series(
                model.predict(base[list(cfg["features"])]) * base.rated_power_kw.to_numpy(),
                index=base.index),
            ("power", "persistence"): reference_values(labels, farm, "power_kw", keys_pers, "ref_time"),
            ("power", "prevday"): reference_values(labels, farm, "power_kw", keys_prev, "ref_time"),
            ("wind", "nwp_ens_mean"): base.nwp_ws_mean,
            ("wind", "persistence"): reference_values(labels, farm, "wind_speed_ms", keys_pers, "ref_time"),
            ("wind", "prevday"): reference_values(labels, farm, "wind_speed_ms", keys_prev, "ref_time"),
        }
        obs = {"power": base.power_kw, "wind": base.wind_speed_ms}
        for (target, method), pred in preds.items():
            frames.append(method_frame(cfg, base, target, method, pred, obs[target]))
    all_pred = pd.concat(frames, ignore_index=True)
    out_path = stage_dir(cfg, "pred") / "val_predictions.parquet"
    all_pred.to_parquet(out_path, index=False)
    for (target, method), grp in all_pred.groupby(["target", "method"]):
        manifest["methods"][f"{target}/{method}"] = {
            "rows": int(len(grp)),
            "label_valid": int(grp.label_valid.sum()),
            "pred_valid": int(grp.pred.notna().sum()),
            "both_valid": int((grp.label_valid & grp.pred.notna()).sum()),
        }
    manifest["out"] = str(out_path)
    manifest["out_md5"] = md5_of(out_path)
    manifest["wall_seconds"] = round(time.time() - started, 2)
    with open(stage_dir(cfg, "pred") / "val_predictions_manifest.json", "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=1, default=str)
    return manifest


if __name__ == "__main__":
    import sys
    main(sys.argv[1] if len(sys.argv) > 1 else None)

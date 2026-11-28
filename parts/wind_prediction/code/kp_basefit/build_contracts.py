"""Wind direct/residual training data contract and historical residual series.

Wind reference B_W(t,h): origin-visible GEFS, per-member interpolated u/v ->
per-member wind speed -> ensemble mean (identical to nwp_ws_mean in features).
Direct target y_W = W_obs; error target r_W = W_obs - B_W; reconstruction
W_hat = B_W + r_hat. origin/valid_time/lead/init_time are kept so residuals
from different origins/leads are never silently concatenated.

residual_supervision_eligible marks rows aligned with the power OOF coverage
(windows from 2023-03-01 on): the power residual route has no out-of-sample
base predictions for Jan-Feb, and the direct-route comparison uses the same
training origin/label set. B_W itself needs no fitting, so r_W is defined for
all rows; the flag keeps the two routes paired.
"""
from __future__ import annotations

import json
import time

import pandas as pd

from .common import (FARMS, load_config, load_statics, md5_of, stage_dir)
from .train_base import build_labels_long

WIND_COLS = ["farm", "turbine", "origin", "valid_time", "lead_hours",
             "init_time", "nwp_available_time", "b_w_ms", "wind_obs_ms",
             "r_w_ms", "label_valid", "partition", "residual_supervision_eligible"]


def wind_contract(cfg: dict, labels: pd.DataFrame) -> dict:
    step = pd.Timedelta(minutes=cfg["step_minutes"])
    horizon = pd.Timedelta(hours=cfg["horizon_hours"])
    blocks = [(pd.Timestamp(b["predict"][0], tz="UTC"),
               pd.Timestamp(b["predict"][1], tz="UTC")) for b in cfg["oof_blocks"]]
    out_paths = {}
    for part in ("train", "val"):
        frames = []
        for farm in FARMS:
            feat = pd.read_parquet(stage_dir(cfg, "features") / f"{farm}.parquet")
            feat = feat.loc[feat.partition == part]
            lab = labels.loc[labels.farm == farm,
                             ["valid_time", "turbine", "wind_speed_ms"]]
            merged = feat.merge(lab, on="valid_time", how="left", validate="m:m")
            merged["farm"] = farm
            frames.append(merged)
        frame = pd.concat(frames, ignore_index=True)
        frame = frame.rename(columns={"nwp_ws_mean": "b_w_ms",
                                      "wind_speed_ms": "wind_obs_ms"})
        frame["r_w_ms"] = frame.wind_obs_ms - frame.b_w_ms
        frame["label_valid"] = frame.wind_obs_ms.notna()
        eligible = frame.partition == "val"
        for plo, phi in blocks:
            eligible = eligible | ((frame.origin + step >= plo)
                                   & (frame.origin + horizon < phi))
        frame["residual_supervision_eligible"] = eligible
        frame = frame[WIND_COLS]
        path = stage_dir(cfg, "contract") / f"wind_{part}.parquet"
        frame.to_parquet(path, index=False)
        out_paths[part] = {"path": str(path), "md5": md5_of(path),
                           "rows": int(len(frame)),
                           "label_valid": int(frame.label_valid.sum()),
                           "eligible": int(frame.residual_supervision_eligible.sum())}
    return out_paths


def hist_wind_residual(cfg: dict, labels: pd.DataFrame,
                       statics: pd.DataFrame) -> dict:
    frames = []
    for farm in FARMS:
        hist = pd.read_parquet(stage_dir(cfg, "nwp_stats") / f"{farm}_hist.parquet")
        lab = labels.loc[labels.farm == farm,
                         ["valid_time", "turbine", "wind_speed_ms"]]
        lab = lab.rename(columns={"valid_time": "timestamp"})
        merged = hist.merge(lab, on="timestamp", how="left", validate="1:m")
        merged["farm"] = farm
        frames.append(merged)
    frame = pd.concat(frames, ignore_index=True)
    frame = frame.rename(columns={"wind_speed_ms": "wind_obs_ms"})
    frame["r_w_ms"] = frame.wind_obs_ms - frame.b_w_ms
    frame = frame[["farm", "turbine", "timestamp", "nwp_init_time",
                   "nwp_available_time", "nwp_lead_hours", "b_w_ms",
                   "wind_obs_ms", "r_w_ms"]]
    path = stage_dir(cfg, "contract") / "hist_wind_residual.parquet"
    frame.to_parquet(path, index=False)
    return {"path": str(path), "md5": md5_of(path), "rows": int(len(frame)),
            "timestamp_range": [str(frame.timestamp.min()), str(frame.timestamp.max())]}


def main(config_path: str | None = None) -> dict:
    cfg = load_config(config_path)
    started = time.time()
    labels = build_labels_long(cfg)
    statics = load_statics(cfg)
    manifest = {
        "contract_version": "kp-wind-contract-1.0",
        "definitions": {
            "b_w_ms": "ensemble mean of per-member wind speed; per member u/v "
                      "linearly interpolated from the 3h GEFS grid to the 10-min "
                      "label time, speed=sqrt(u^2+v^2) per member, then mean; "
                      "init chosen per origin by frozen issue_runs (7h lag)",
            "y_w_direct": "wind_obs_ms",
            "r_w_error": "wind_obs_ms - b_w_ms",
            "reconstruction": "w_hat_ms = b_w_ms + r_hat_ms (exact identity)",
            "power_residual": "r_p_kw = power_obs_kw - p_base_kw; "
                              "p_hat_kw = p_base_kw + r_hat_kw (exact identity)",
            "hist_residual_rule": "each historical timestamp s uses the latest "
                                  "GEFS init with init+7h <= s; nwp_lead_hours "
                                  "records the lead actually used",
        },
        "wind": wind_contract(cfg, labels),
        "hist_wind_residual": hist_wind_residual(cfg, labels, statics),
        "power_oof": {}, "wall_seconds": None,
    }
    for path in sorted(stage_dir(cfg, "oof").glob("power_*.parquet")):
        manifest["power_oof"][path.stem] = {"path": str(path), "md5": md5_of(path)}
    val = stage_dir(cfg, "pred") / "power_val.parquet"
    manifest["power_oof"]["val_frozen_base"] = {"path": str(val), "md5": md5_of(val)}
    manifest["wall_seconds"] = round(time.time() - started, 2)
    with open(stage_dir(cfg, "contract") / "manifest.json", "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=1, default=str)
    return manifest


if __name__ == "__main__":
    import sys
    main(sys.argv[1] if len(sys.argv) > 1 else None)

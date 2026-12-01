"""Fit the pooled NWP+static power base (CatBoost) and produce OOF residuals.

Design (kimi-task-base-fit.md, fixed):
- target P / rated_power, pooled over all turbines of both farms, no turbine ID;
- inputs: origin-visible GEFS ensemble mean/spread, u/v, wind speed, temperature,
  pressure, lead time, plus rated_power/hub_height/rotor_diameter/model/coordinates;
- OOF: fit Jan-Feb -> predict Mar-Apr; fit Jan-Apr -> predict May-Jun;
  fit Jan-Jun -> predict Jul-Aug; frozen fit Jan-Aug -> predict Sep-Oct (validation);
- a full 24h label window never crosses a fit/predict block boundary;
- predictions are NOT clipped to [0, rated]; negative/over-rated labels are kept.
"""
from __future__ import annotations

import json
import time

import numpy as np
import pandas as pd

from .common import (FARMS, load_config, load_scada, load_statics, md5_of,
                     stage_dir)

PRED_KEEP = ["farm", "turbine", "origin", "valid_time", "lead_hours",
             "partition", "nwp_ws_mean", "power_kw", "wind_speed_ms"]


def build_labels_long(cfg: dict) -> pd.DataFrame:
    """All turbines' SCADA labels in long form, cached under run_root."""
    cache = stage_dir(cfg, "labels") / "labels_long.parquet"
    if cache.exists():
        return pd.read_parquet(cache)
    frames = []
    for turbine in load_statics(cfg).itertuples():
        frame = load_scada(cfg, turbine.turbine).reset_index()
        frame = frame.rename(columns={"timestamp": "valid_time"})
        frame["turbine"] = turbine.turbine
        frame["farm"] = turbine.farm
        frames.append(frame)
    labels = pd.concat(frames, ignore_index=True)
    labels.to_parquet(cache, index=False)
    return labels


def assemble(cfg: dict, statics: pd.DataFrame, labels: pd.DataFrame,
             window_lo: pd.Timestamp, window_hi: pd.Timestamp) -> pd.DataFrame:
    """Feature rows whose full label window lies in [window_lo, window_hi), joined
    with per-turbine labels and static parameters."""
    horizon = pd.Timedelta(hours=cfg["horizon_hours"])
    step = pd.Timedelta(minutes=cfg["step_minutes"])
    parts = []
    for farm in FARMS:
        feat = pd.read_parquet(stage_dir(cfg, "features") / f"{farm}.parquet")
        keep = (feat.origin + step >= window_lo) & (feat.origin + horizon < window_hi)
        feat = feat.loc[keep]
        lab = labels.loc[labels.farm == farm,
                         ["valid_time", "turbine", "power_kw", "wind_speed_ms"]]
        merged = feat.merge(lab, on="valid_time", how="left", validate="m:m")
        merged["farm"] = farm
        parts.append(merged)
    frame = pd.concat(parts, ignore_index=True)
    frame = frame.merge(statics.drop(columns=["farm"]), on="turbine",
                        how="left", validate="m:1")
    return frame


def fit_catboost(cfg: dict, train: pd.DataFrame):
    from catboost import CatBoostRegressor, Pool
    params = dict(cfg["catboost"])
    features = list(cfg["features"])
    cat_idx = [features.index(c) for c in cfg["categorical_features"]]
    usable = train.dropna(subset=["power_kw"] + [f for f in features if f != "model"])
    pool = Pool(usable[features], label=usable.power_kw / usable.rated_power_kw,
                cat_features=cat_idx)
    model = CatBoostRegressor(**params)
    started = time.time()
    model.fit(pool, verbose=50)
    fit_seconds = round(time.time() - started, 2)
    return model, usable, fit_seconds


def predict_kw(model, cfg: dict, frame: pd.DataFrame) -> np.ndarray:
    return model.predict(frame[list(cfg["features"])]) * frame.rated_power_kw.to_numpy()


def save_reload_check(model, cfg: dict, frame: pd.DataFrame, model_path) -> dict:
    from catboost import CatBoostRegressor
    model.save_model(str(model_path))
    reloaded = CatBoostRegressor().load_model(str(model_path))
    sample = frame.sample(n=min(2000, len(frame)), random_state=cfg["seed"])
    a = predict_kw(model, cfg, sample)
    b = predict_kw(reloaded, cfg, sample)
    max_abs = float(np.max(np.abs(a - b))) if len(a) else 0.0
    return {"path": str(model_path), "md5": md5_of(model_path),
            "reload_max_abs_diff_kw": max_abs, "ok": bool(max_abs < 1e-6)}


def fit_segment(cfg: dict, name: str, fit_lo: str, fit_hi: str,
                pred_lo: str, pred_hi: str, statics, labels) -> dict:
    lo, hi = pd.Timestamp(fit_lo, tz="UTC"), pd.Timestamp(fit_hi, tz="UTC")
    plo, phi = pd.Timestamp(pred_lo, tz="UTC"), pd.Timestamp(pred_hi, tz="UTC")
    assert hi <= plo, "fit labels must end before the predicted block starts"
    train = assemble(cfg, statics, labels, lo, hi)
    horizon = pd.Timedelta(hours=cfg["horizon_hours"])
    assert train.origin.max() + horizon < hi, "training label window crosses fit boundary"
    model, usable, fit_seconds = fit_catboost(cfg, train)
    block = assemble(cfg, statics, labels, plo, phi)
    assert block.origin.min() + pd.Timedelta(minutes=cfg["step_minutes"]) >= plo
    block = block.copy()
    block["p_base_kw"] = predict_kw(model, cfg, block)
    check = save_reload_check(model, cfg, block.dropna(subset=["power_kw"]),
                              stage_dir(cfg, "models") / f"base_{name}.cbm")
    out = block[PRED_KEEP + ["rated_power_kw", "p_base_kw"]].rename(
        columns={"power_kw": "power_obs_kw", "wind_speed_ms": "wind_obs_ms"})
    out["r_p_kw"] = out.power_obs_kw - out.p_base_kw
    out["label_valid"] = out.power_obs_kw.notna()
    if name == "final":
        pred_path = stage_dir(cfg, "pred") / "power_val.parquet"
    else:
        pred_path = stage_dir(cfg, "oof") / f"power_{name}.parquet"
    out.to_parquet(pred_path, index=False)
    dist = {
        "n_feature_rows": int(len(train)), "n_train_rows": int(len(usable)),
        "n_origins": int(train.origin.nunique()),
        "rows_by_turbine": usable.groupby("turbine").size().astype(int).to_dict(),
        "rows_by_month": usable.valid_time.dt.strftime("%Y-%m").value_counts().sort_index().astype(int).to_dict(),
        "rows_by_lead_bin": {str(k): int(v) for k, v in usable.lead_hours.pipe(
            lambda s: pd.cut(s, [0, 1, 6, 12, 24])).value_counts().sort_index().items()},
        "n_pred_rows": int(len(out)), "pred_label_valid": int(out.label_valid.sum()),
    }
    return {"name": name, "fit_range": [fit_lo, fit_hi], "predict_range": [pred_lo, pred_hi],
            "fit_seconds": fit_seconds, "model": check, "pred_out": str(pred_path),
            "pred_out_md5": md5_of(pred_path), "train_distribution": dist}


def main(config_path: str | None = None) -> dict:
    cfg = load_config(config_path)
    started = time.time()
    statics = load_statics(cfg)
    labels = build_labels_long(cfg)
    manifest = {"segments": [], "wall_seconds": None}
    for i, block in enumerate(cfg["oof_blocks"]):
        manifest["segments"].append(fit_segment(
            cfg, f"oof{i+1}", *block["fit"], *block["predict"], statics, labels))
    manifest["segments"].append(fit_segment(
        cfg, "final", *cfg["final_fit"], *cfg["partitions"]["val"], statics, labels))
    manifest["wall_seconds"] = round(time.time() - started, 2)
    with open(stage_dir(cfg, "models") / "manifest.json", "w", encoding="utf-8") as fh:
        json.dump(manifest, fh, indent=1, default=str)
    return manifest


if __name__ == "__main__":
    import sys
    main(sys.argv[1] if len(sys.argv) > 1 else None)

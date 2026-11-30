"""144 x 10 min GEFS model v3: all 144 leads in training, origins sampled every 6 h.

v3 samples origins (00/06/12/18) and trains on all 144 leads.
Use the corrected v1 for comparison: the original v1 also had a weather
index bug, so its published scores do not isolate the sampling change.

Usage:
    python scripts/gefs_model_144_v3.py --period val
    python scripts/gefs_model_144_v3.py --period test
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
TEAM_CODE = ROOT.parents[1] / "wind_prediction" / "code"
if not TEAM_CODE.exists():  # legacy standalone layout
    TEAM_CODE = ROOT / "_team" / "parts" / "wind_prediction" / "code"
sys.path.insert(0, str(TEAM_CODE))

from forecast_contract import (  # noqa: E402
    add_contract_args, causal_history, partition_rows, prediction_origins,
    run_tag, save_contract, validate_predictions,
)

GEFS = ROOT / "data" / "raw" / "gefs_2023"
OUT = ROOT / "data" / "features"
RESULTS = ROOT / "results" / "block1" / "gefs_model_144_v3"
AVAILABILITY_HOURS = 7
SCADA_DELAY_MINUTES = 10
LEADS = np.arange(1, 145)
ORIGIN_STEP = 6
FEATURES = [
    "gfs_speed", "gfs_temp", "gfs_pres", "lead_hours",
    "target_hour", "target_month",
    "p_hist_1h", "p_hist_6h", "ws_hist_1h", "ws_hist_6h",
    "rated_kw", "hub_height", "rotor_diameter", "site_code",
]


def load_gefs() -> dict[str, dict[str, np.ndarray]]:
    out = {}
    for path in sorted(GEFS.glob("*.npz")):
        z = np.load(path)
        out[path.stem] = {f"{farm}|{k}": z[f"{farm}|{k}"]
                          for farm in FARMS for k in ("speed", "temp", "pres")}
    return out


def gfs_matrix(gefs: dict, farm: str, origins: pd.DatetimeIndex) -> tuple[np.ndarray, np.ndarray]:
    n = len(origins)
    feats = np.full((n, 144, 3), np.nan, dtype=np.float32)
    init_days = np.where(origins.hour >= AVAILABILITY_HOURS,
                         origins.normalize(), origins.normalize() - pd.Timedelta(days=1))
    starts = np.asarray(((origins - pd.DatetimeIndex(init_days)) / pd.Timedelta(minutes=10)).astype(int))
    days = np.asarray(pd.DatetimeIndex(init_days).strftime("%Y-%m-%d"))
    for d in np.unique(days):
        if d not in gefs:
            continue
        mask = days == d
        idx = starts[mask][:, None] + LEADS[None, :]
        for j, key in enumerate(("speed", "temp", "pres")):
            series = gefs[d][f"{farm}|{key}"]
            valid = idx < len(series)
            feats[mask, :, j] = np.where(valid, series[np.clip(idx, 0, len(series) - 1)], np.nan)
    return feats, np.isfinite(feats).all(axis=(1, 2))


def hist_at(arr: np.ndarray, positions: np.ndarray, npts: int) -> np.ndarray:
    return causal_history(arr, positions, npts, SCADA_DELAY_MINUTES)


def build_rows(gefs: dict) -> pd.DataFrame:
    meta = site_metadata()
    hours = pd.date_range("2023-01-01", "2023-12-31 23:00", freq="h")[::ORIGIN_STEP]
    grid = pd.date_range("2023-01-01", "2023-12-31 23:50", freq="10min")
    frames = []
    for farm, cfg in FARMS.items():
        feats, ok = gfs_matrix(gefs, farm, hours)
        for tid in sorted({t for (f, t) in meta if f == farm}):
            m = meta[(farm, tid)]
            part = pd.read_parquet(
                ROOT / "data" / "cleaned" / cfg["site"] / f"{cfg['site']}_10min_2023.parquet",
                columns=["timestamp_utc", "turbine_id", "p_clean_kw", "wind_speed_ms", "valid"],
            )
            part = part[(part.turbine_id == tid) & part.valid].set_index("timestamp_utc").sort_index()
            p10 = (part["p_clean_kw"] / m["rated"]).reindex(grid).to_numpy()
            w10 = part["wind_speed_ms"].reindex(grid).to_numpy()
            pos0 = np.asarray(((hours - grid[0]) / pd.Timedelta(minutes=10)).astype(int))
            base = pd.DataFrame({
                "origin": hours, "farm": farm, "turbine": tid,
                "p_hist_1h": hist_at(p10, pos0, 6), "p_hist_6h": hist_at(p10, pos0, 36),
                "ws_hist_1h": hist_at(w10, pos0, 6), "ws_hist_6h": hist_at(w10, pos0, 36),
            })
            for lead in LEADS:
                idx = pos0 + lead
                valid = (idx < len(p10)) & ok
                target_time = hours[valid] + pd.Timedelta(minutes=10 * int(lead))
                frames.append(base.iloc[valid].assign(
                    valid_time=target_time,
                    y=p10[idx[valid]],
                    gfs_speed=feats[valid, int(lead) - 1, 0],
                    gfs_temp=feats[valid, int(lead) - 1, 1],
                    gfs_pres=feats[valid, int(lead) - 1, 2],
                    lead_hours=lead / 6.0,
                    target_hour=target_time.hour,
                    target_month=target_time.month,
                    rated_kw=m["rated"], hub_height=m["hub"],
                    rotor_diameter=92.0 if m["model"] == "MM92" else 82.0,
                    site_code=0 if farm == "Kelmarsh" else 1,
                ))
    rows = pd.concat(frames, ignore_index=True)
    return rows.dropna(subset=["y", "gfs_speed", "p_hist_6h", "ws_hist_6h"])


def predict(model, gefs, farm, cfg, meta, test_hours, tag, preds):
    grid = pd.date_range("2023-01-01", "2023-12-31 23:50", freq="10min")
    feats, ok = gfs_matrix(gefs, farm, test_hours)
    for tid in sorted({t for (f, t) in meta if f == farm}):
        m = meta[(farm, tid)]
        part = pd.read_parquet(
            ROOT / "data" / "cleaned" / cfg["site"] / f"{cfg['site']}_10min_2023.parquet",
            columns=["timestamp_utc", "turbine_id", "p_clean_kw", "wind_speed_ms", "valid"],
        )
        part = part[(part.turbine_id == tid) & part.valid].set_index("timestamp_utc").sort_index()
        p10 = (part["p_clean_kw"] / m["rated"]).reindex(grid).to_numpy()
        w10 = part["wind_speed_ms"].reindex(grid).to_numpy()
        pos0 = np.asarray(((test_hours - grid[0]) / pd.Timedelta(minutes=10)).astype(int))
        N = len(test_hours)
        pos = (pos0[:, None] + LEADS[None, :]).ravel()
        target_time = pd.DatetimeIndex(np.repeat(test_hours, 144)) + pd.to_timedelta(np.tile(LEADS, N) * 10, unit="min")
        X = np.column_stack([
            feats.reshape(-1, 3),
            np.tile(LEADS / 6.0, N),
            target_time.hour, target_time.month,
            np.repeat(hist_at(p10, pos0, 6), 144), np.repeat(hist_at(p10, pos0, 36), 144),
            np.repeat(hist_at(w10, pos0, 6), 144), np.repeat(hist_at(w10, pos0, 36), 144),
            np.full(N * 144, m["rated"]), np.full(N * 144, m["hub"]),
            np.full(N * 144, 92.0 if m["model"] == "MM92" else 82.0),
            np.full(N * 144, 0 if farm == "Kelmarsh" else 1),
        ])
        valid = (pos < len(p10)) & np.repeat(ok, 144)
        valid &= np.repeat(np.isfinite(hist_at(p10, pos0, 36)) & np.isfinite(hist_at(w10, pos0, 36)), 144)
        pred = np.full(len(X), np.nan)
        if valid.any():
            pred[valid] = model.predict(X[valid]) * m["rated"]
        pred[~np.isfinite(pred)] = np.nan
        obs = p10[pos] * m["rated"]
        preds.append(pd.DataFrame({
            "target": "power", "method": tag,
            "farm": farm, "turbine": tid,
            "origin": np.repeat(test_hours, 144),
            "valid_time": target_time,
            "lead_hours": np.tile(LEADS / 6.0, N),
            "pred": pred, "obs": obs,
            "label_valid": np.isfinite(obs),
            "input_valid": valid, "rated_power_kw": m["rated"],
        }))


def main() -> None:
    global AVAILABILITY_HOURS, SCADA_DELAY_MINUTES, FARMS, site_metadata
    ap = argparse.ArgumentParser()
    ap.add_argument("--period", choices=["val", "test"], default="val")
    add_contract_args(ap)
    args = ap.parse_args()
    run_name = "gefs_model_144_v3_" + run_tag(args)
    AVAILABILITY_HOURS = args.gefs_delay_hours
    SCADA_DELAY_MINUTES = args.scada_delay_minutes
    result_dir = RESULTS.parent / run_name / args.period
    path = OUT / f"_{run_name}_{args.period}_predictions.parquet"
    if path.exists() or result_dir.exists():
        raise FileExistsError(f"Refusing to overwrite existing run: {result_dir}")

    # Optional training dependencies are not needed for --help or contract tests.
    import lightgbm as lgb
    from kp_basefit.common import load_config
    from kp_basefit.score import write_outputs
    from align_teammate_physical import FARMS, site_metadata

    gefs = load_gefs()
    rows = build_rows(gefs)
    print(f"rows {len(rows):,}", flush=True)
    train = partition_rows(rows, "train")
    stop = partition_rows(rows, "stop")
    model = lgb.LGBMRegressor(
        n_estimators=1500, learning_rate=0.05, num_leaves=63,
        subsample=0.8, colsample_bytree=0.8, min_child_samples=60,
        random_state=0, n_jobs=4, verbose=-1,
    )
    model.fit(train[FEATURES], train["y"],
              eval_set=[(stop[FEATURES], stop["y"])], eval_metric="rmse",
              callbacks=[lgb.early_stopping(80, verbose=False)])
    print(f"best_iter {model.best_iteration_}", flush=True)

    meta = site_metadata()
    hours = pd.date_range("2023-01-01", "2023-12-31 23:00", freq="h")
    test_hours = prediction_origins(hours, args.period)
    preds = []
    for farm, cfg in FARMS.items():
        predict(model, gefs, farm, cfg, meta, test_hours,
                f"lgbm_{run_name}_{args.period}", preds)
        print(f"predicted {farm}", flush=True)
    out = pd.concat(preds, ignore_index=True)
    validate_predictions(out, args.period)
    OUT.mkdir(parents=True, exist_ok=True)
    result_dir.mkdir(parents=True, exist_ok=False)
    out.to_parquet(path, index=False)
    save_contract(result_dir, args, __file__, rows, out)
    cfg = load_config(str(TEAM_CODE / "kp_basefit" / "config.json"))
    write_outputs(cfg, path, result_dir)
    farm = pd.read_csv(result_dir / "metrics_farm.csv")
    print(farm[(farm["mask"] == "own_mask") & (farm["lead_bin"] == "all")][
        ["farm", "rmse", "mae", "nrmse"]].round(1).to_string(index=False))


if __name__ == "__main__":
    main()

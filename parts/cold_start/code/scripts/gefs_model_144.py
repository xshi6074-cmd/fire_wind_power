"""GEFS forecast model at the teammate's native 144 x 10 min protocol.

Hourly origins, 24 h horizon = 144 ten-minute points. Training uses every 6th
lead (24 per origin) to keep the table manageable; inference and scoring use all
144. Early stopping uses an internal slice (2023-08-15..09-01), so Sep-Oct is a
development report window; all splits purge crossing label windows.

Usage:
    python scripts/gefs_model_144.py            # full run
    python scripts/gefs_model_144.py --quick    # smoke test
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
RESULTS = ROOT / "results" / "block1" / "gefs_model_144"
AVAILABILITY_HOURS = 7
SCADA_DELAY_MINUTES = 10
LEADS = np.arange(1, 145)              # 10-min steps
TRAIN_LEADS = np.arange(1, 145, 6)     # 24 per origin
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
        out[path.stem] = {
            f"{farm}|{k}": z[f"{farm}|{k}"] for farm in FARMS for k in ("speed", "temp", "pres")
        }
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
            block = np.where(valid, series[np.clip(idx, 0, len(series) - 1)], np.nan)
            feats[mask, :, j] = block
    return feats, np.isfinite(feats).all(axis=(1, 2))


def build_rows(gefs: dict, quick: bool) -> pd.DataFrame:
    meta = site_metadata()
    hours = pd.date_range("2023-01-01", "2023-12-31 23:00", freq="h")
    frames = []
    for farm, cfg in FARMS.items():
        feats, ok = gfs_matrix(gefs, farm, hours)
        for tid in sorted({t for (f, t) in meta if f == farm})[: (1 if quick else 99)]:
            m = meta[(farm, tid)]
            part = pd.read_parquet(
                ROOT / "data" / "cleaned" / cfg["site"] / f"{cfg['site']}_10min_2023.parquet",
                columns=["timestamp_utc", "turbine_id", "p_clean_kw", "wind_speed_ms", "valid"],
            )
            part = part[(part.turbine_id == tid) & part.valid].set_index("timestamp_utc").sort_index()
            grid = pd.date_range("2023-01-01", "2023-12-31 23:50", freq="10min")
            p10 = (part["p_clean_kw"] / m["rated"]).reindex(grid).to_numpy()
            w10 = part["wind_speed_ms"].reindex(grid).to_numpy()
            origin_pos = (hours - grid[0]) / pd.Timedelta(minutes=10)
            origin_pos = origin_pos.astype(int)

            def hist(arr, npts):
                return causal_history(arr, origin_pos, npts, SCADA_DELAY_MINUTES)

            p1, p6 = hist(p10, 6), hist(p10, 36)
            w1, w6 = hist(w10, 6), hist(w10, 36)
            base = pd.DataFrame({
                "origin": hours, "farm": farm, "turbine": tid,
                "p_hist_1h": p1, "p_hist_6h": p6, "ws_hist_1h": w1, "ws_hist_6h": w6,
            })
            for lead in TRAIN_LEADS:
                idx = origin_pos + lead
                valid = (idx < len(p10)) & ok
                valid_idx = idx[valid]
                target_time = hours[valid] + pd.Timedelta(minutes=10 * int(lead))
                drop = base.iloc[valid].assign(
                    valid_time=target_time,
                    y=p10[valid_idx],
                    gfs_speed=feats[valid, int(lead) - 1, 0],
                    gfs_temp=feats[valid, int(lead) - 1, 1],
                    gfs_pres=feats[valid, int(lead) - 1, 2],
                    lead_hours=lead / 6.0,
                    target_hour=target_time.hour,
                    target_month=target_time.month,
                    rated_kw=m["rated"], hub_height=m["hub"],
                    rotor_diameter=92.0 if m["model"] == "MM92" else 82.0,
                    site_code=0 if farm == "Kelmarsh" else 1,
                )
                frames.append(drop)
    rows = pd.concat(frames, ignore_index=True)
    return rows.dropna(subset=["y", "gfs_speed", "p_hist_6h", "ws_hist_6h"])


def main() -> None:
    global AVAILABILITY_HOURS, SCADA_DELAY_MINUTES, FARMS, site_metadata
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--period", choices=["val", "test"], default="val")
    add_contract_args(ap)
    args = ap.parse_args()
    run_name = "gefs_model_144_" + run_tag(args)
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
    print(f"gefs days: {len(gefs)}", flush=True)
    rows = build_rows(gefs, args.quick)
    train = partition_rows(rows, "train")
    stop = partition_rows(rows, "stop")
    report = partition_rows(rows, "val")
    print(f"rows train {len(train):,} stop {len(stop):,} report {len(report):,}")

    model = lgb.LGBMRegressor(
        n_estimators=1500, learning_rate=0.05, num_leaves=63,
        subsample=0.8, colsample_bytree=0.8, min_child_samples=60,
        random_state=0, n_jobs=4, verbose=-1,
    )
    model.fit(train[FEATURES], train["y"],
              eval_set=[(stop[FEATURES], stop["y"])], eval_metric="rmse",
              callbacks=[lgb.early_stopping(80, verbose=False)])
    print(f"best_iteration {model.best_iteration_}")

    if args.quick:
        return

    meta = site_metadata()
    hours = pd.date_range("2023-01-01", "2023-12-31 23:00", freq="h")
    test_hours = prediction_origins(hours, args.period)
    grid = pd.date_range("2023-01-01", "2023-12-31 23:50", freq="10min")
    preds = []
    for farm, cfg in FARMS.items():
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
            origin_pos = np.asarray(((test_hours - grid[0]) / pd.Timedelta(minutes=10)).astype(int))

            def hist(arr, npts):
                return causal_history(arr, origin_pos, npts, SCADA_DELAY_MINUTES)

            p1, p6, w1, w6 = hist(p10, 6), hist(p10, 36), hist(w10, 6), hist(w10, 36)
            N = len(test_hours)
            X = np.empty((N * 144, len(FEATURES)), dtype=np.float32)
            meta_cols = {"origin": np.repeat(test_hours, 144),
                         "lead": np.tile(LEADS, N),
                         "pos": (origin_pos[:, None] + LEADS[None, :]).ravel(),
                         "farm": farm, "turbine": tid}
            p1r, p6r, w1r, w6r = (np.repeat(v, 144) for v in (p1, p6, w1, w6))
            gfs_flat = feats.reshape(-1, 3)
            lead_valid = (meta_cols["pos"] < len(p10)) & np.repeat(ok, 144)
            lead_hours = np.tile(LEADS / 6.0, N)
            target_time = pd.DatetimeIndex(np.repeat(test_hours, 144)) + pd.to_timedelta(np.tile(LEADS, N) * 10, unit="min")
            X[:] = np.column_stack([
                gfs_flat[:, 0], gfs_flat[:, 1], gfs_flat[:, 2], lead_hours,
                target_time.hour, target_time.month, p1r, p6r, w1r, w6r,
                np.full(N * 144, m["rated"]), np.full(N * 144, m["hub"]),
                np.full(N * 144, 92.0 if m["model"] == "MM92" else 82.0),
                np.full(N * 144, 0 if farm == "Kelmarsh" else 1),
            ])[: len(X)]
            lead_valid &= np.isfinite(p6r) & np.isfinite(w6r)
            pred = np.full(len(X), np.nan)
            if lead_valid.any():
                pred[lead_valid] = model.predict(X[lead_valid]) * m["rated"]
            pred[~np.isfinite(pred)] = np.nan
            pos = meta_cols["pos"]
            obs = p10[pos] * m["rated"]
            preds.append(pd.DataFrame({
                "target": "power", "method": f"lgbm_{run_name}_{args.period}",
                "farm": farm, "turbine": tid,
                "origin": meta_cols["origin"],
                "valid_time": target_time,
                "lead_hours": lead_hours,
                "pred": pred, "obs": obs, "label_valid": np.isfinite(obs),
                "input_valid": lead_valid, "rated_power_kw": m["rated"],
            }))
            print(f"predicted {farm} {tid}", flush=True)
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

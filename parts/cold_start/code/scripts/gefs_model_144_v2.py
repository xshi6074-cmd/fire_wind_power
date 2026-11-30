"""144 x 10 min GEFS model v2: ensemble spread + per-farm models.

Changes vs v1:
  - adds `gfs_speed_std` (31-member spread) from data/raw/gefs_2023_std
  - trains one model per farm
  - `--tune` switches to a larger/slower LightGBM (optimisation step)

Usage:
    python scripts/gefs_model_144_v2.py --period val
    python scripts/gefs_model_144_v2.py --period test
    python scripts/gefs_model_144_v2.py --period val --tune
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
TEAM_CODE = ROOT / "_team" / "parts" / "wind_prediction" / "code"
sys.path.insert(0, str(TEAM_CODE))

import lightgbm as lgb  # noqa: E402
from kp_basefit.common import load_config  # noqa: E402
from kp_basefit.score import write_outputs  # noqa: E402
from align_teammate_physical import FARMS, site_metadata  # noqa: E402

GEFS = ROOT / "data" / "raw" / "gefs_2023"
GEFS_STD = ROOT / "data" / "raw" / "gefs_2023_std"
OUT = ROOT / "data" / "features"
RESULTS = ROOT / "results" / "block1" / "gefs_model_144_v2"
AVAILABILITY_HOURS = 7
LEADS = np.arange(1, 145)
TRAIN_LEADS = np.arange(1, 145, 6)
FEATURES = [
    "gfs_speed", "gfs_speed_std", "gfs_temp", "gfs_pres", "lead_hours",
    "target_hour", "target_month",
    "p_hist_1h", "p_hist_6h", "ws_hist_1h", "ws_hist_6h",
    "rated_kw", "hub_height", "rotor_diameter", "site_code",
]
TRAIN_END = pd.Timestamp("2023-09-01")
VALID_END = pd.Timestamp("2023-11-01")
STOP_START = pd.Timestamp("2023-08-15")


def load_gefs() -> dict[str, dict[str, np.ndarray]]:
    out = {}
    for path in sorted(GEFS.glob("*.npz")):
        z = np.load(path)
        std_path = GEFS_STD / path.name
        std = np.load(std_path) if std_path.exists() else None
        out[path.stem] = {f"{farm}|{k}": z[f"{farm}|{k}"] for farm in FARMS for k in ("speed", "temp", "pres")}
        if std is not None:
            for farm in FARMS:
                out[path.stem][f"{farm}|speed_std"] = std[f"{farm}|speed_std"]
    return out


def gfs_matrix(gefs: dict, farm: str, origins: pd.DatetimeIndex) -> tuple[np.ndarray, np.ndarray]:
    n = len(origins)
    feats = np.full((n, 144, 4), np.nan, dtype=np.float32)
    init_days = np.where(origins.hour >= AVAILABILITY_HOURS,
                         origins.normalize(), origins.normalize() - pd.Timedelta(days=1))
    starts = np.asarray(((origins - pd.DatetimeIndex(init_days)) / pd.Timedelta(minutes=10)).astype(int))
    days = np.asarray(pd.DatetimeIndex(init_days).strftime("%Y-%m-%d"))
    for d in np.unique(days):
        if d not in gefs:
            continue
        mask = days == d
        idx = starts[mask][:, None] + LEADS[None, :]
        for j, key in enumerate(("speed", "speed_std", "temp", "pres")):
            full = f"{farm}|{key}"
            if full not in gefs[d]:
                continue
            series = gefs[d][full]
            valid = idx < len(series)
            block = np.where(valid, series[np.clip(idx, 0, len(series) - 1)], np.nan)
            feats[mask, :, j] = block
    return feats, np.isfinite(feats).all(axis=(1, 2))


def build_rows(gefs: dict) -> pd.DataFrame:
    meta = site_metadata()
    hours = pd.date_range("2023-01-01", "2023-12-31 23:00", freq="h")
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
            origin_pos = np.asarray(((hours - grid[0]) / pd.Timedelta(minutes=10)).astype(int))

            def hist(arr, npts):
                out = np.full(len(hours), np.nan, dtype=np.float32)
                for i, pos in enumerate(origin_pos):
                    if pos - npts + 1 >= 0:
                        out[i] = np.nanmean(arr[pos - npts + 1:pos + 1])
                return out

            base = pd.DataFrame({
                "origin": hours, "farm": farm, "turbine": tid,
                "p_hist_1h": hist(p10, 6), "p_hist_6h": hist(p10, 36),
                "ws_hist_1h": hist(w10, 6), "ws_hist_6h": hist(w10, 36),
            })
            for k_i, lead in enumerate(TRAIN_LEADS):
                idx = origin_pos + lead
                valid = (idx < len(p10)) & ok
                target_time = hours[valid] + pd.Timedelta(minutes=10 * int(lead))
                frames.append(base.iloc[valid].assign(
                    y=p10[idx[valid]],
                    gfs_speed=feats[valid, k_i, 0],
                    gfs_speed_std=feats[valid, k_i, 1],
                    gfs_temp=feats[valid, k_i, 2],
                    gfs_pres=feats[valid, k_i, 3],
                    lead_hours=lead / 6.0,
                    target_hour=target_time.hour,
                    target_month=target_time.month,
                    rated_kw=m["rated"], hub_height=m["hub"],
                    rotor_diameter=92.0 if m["model"] == "MM92" else 82.0,
                    site_code=0 if farm == "Kelmarsh" else 1,
                ))
    rows = pd.concat(frames, ignore_index=True)
    return rows.dropna(subset=["y", "gfs_speed", "gfs_speed_std", "p_hist_6h", "ws_hist_6h"])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--period", choices=["val", "test"], default="val")
    ap.add_argument("--tune", action="store_true")
    ap.add_argument("--pooled", action="store_true")
    args = ap.parse_args()
    gefs = load_gefs()
    print(f"gefs days {len(gefs)} (std {sum('Kelmarsh|speed_std' in v for v in gefs.values())})",
          flush=True)
    rows = build_rows(gefs)
    print(f"rows {len(rows):,}", flush=True)
    params = dict(
        n_estimators=3000 if args.tune else 1500,
        learning_rate=0.03 if args.tune else 0.05,
        num_leaves=127 if args.tune else 63,
        min_child_samples=80 if args.tune else 60,
        subsample=0.8, colsample_bytree=0.8,
        random_state=0, n_jobs=4, verbose=-1,
    )
    meta = site_metadata()
    hours = pd.date_range("2023-01-01", "2023-12-31 23:00", freq="h")
    if args.period == "val":
        test_hours = hours[(hours >= TRAIN_END) & (hours < VALID_END)]
    else:
        test_hours = hours[hours >= VALID_END]
    grid = pd.date_range("2023-01-01", "2023-12-31 23:50", freq="10min")
    preds = []
    shared = None
    if args.pooled:
        tr = rows[rows.origin < STOP_START]
        st = rows[(rows.origin >= STOP_START) & (rows.origin < TRAIN_END)]
        shared = lgb.LGBMRegressor(**params)
        shared.fit(tr[FEATURES], tr["y"], eval_set=[(st[FEATURES], st["y"])], eval_metric="rmse", callbacks=[lgb.early_stopping(80, verbose=False)])
        print(f"pooled best_iter {shared.best_iteration_}", flush=True)
    for farm, cfg in FARMS.items():
        train = rows[(rows.farm == farm) & (rows.origin < STOP_START)]
        stop = rows[(rows.farm == farm) & (rows.origin >= STOP_START) & (rows.origin < TRAIN_END)]
        model = shared if shared is not None else lgb.LGBMRegressor(**params)
        if shared is None:
            model.fit(train[FEATURES], train["y"],
                  eval_set=[(stop[FEATURES], stop["y"])], eval_metric="rmse",
                      callbacks=[lgb.early_stopping(80, verbose=False)])
            print(f"{farm}: train {len(train):,} best_iter {model.best_iteration_}", flush=True)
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
                out = np.full(len(test_hours), np.nan, dtype=np.float32)
                for i, pos in enumerate(origin_pos):
                    if pos - npts + 1 >= 0:
                        out[i] = np.nanmean(arr[pos - npts + 1:pos + 1])
                return out

            N = len(test_hours)
            pos = (origin_pos[:, None] + LEADS[None, :]).ravel()
            target_time = pd.DatetimeIndex(np.repeat(test_hours, 144)) + pd.to_timedelta(np.tile(LEADS, N) * 10, unit="min")
            X = np.column_stack([
                feats.reshape(-1, 4),
                np.tile(LEADS / 6.0, N),
                target_time.hour, target_time.month,
                np.repeat(hist(p10, 6), 144), np.repeat(hist(p10, 36), 144),
                np.repeat(hist(w10, 6), 144), np.repeat(hist(w10, 36), 144),
                np.full(N * 144, m["rated"]), np.full(N * 144, m["hub"]),
                np.full(N * 144, 92.0 if m["model"] == "MM92" else 82.0),
                np.full(N * 144, 0 if farm == "Kelmarsh" else 1),
            ])
            valid = (pos < len(p10)) & np.repeat(ok, 144)
            pred = model.predict(X[valid]) * m["rated"]
            obs = p10[pos[valid]] * m["rated"]
            preds.append(pd.DataFrame({
                "target": "power", "method": f"lgbm_gefs_144_v2_{args.period}{'_tuned' if args.tune else ''}",
                "farm": farm, "turbine": tid,
                "origin": np.repeat(test_hours, 144)[valid],
                "valid_time": target_time[valid],
                "lead_hours": np.tile(LEADS / 6.0, N)[valid],
                "pred": pred, "obs": obs,
                "label_valid": np.isfinite(obs) & np.isfinite(pred),
                "rated_power_kw": m["rated"],
            }))
            print(f"predicted {farm} {tid}", flush=True)
    out = pd.concat(preds, ignore_index=True)
    OUT.mkdir(parents=True, exist_ok=True)
    RESULTS.mkdir(parents=True, exist_ok=True)
    path = OUT / f"_gefs_model_144_v2_{args.period}_predictions.parquet"
    out.to_parquet(path, index=False)
    cfg = load_config(str(TEAM_CODE / "kp_basefit" / "config.json"))
    write_outputs(cfg, path, RESULTS)
    farm = pd.read_csv(RESULTS / "metrics_farm.csv")
    print(farm[(farm["mask"] == "own_mask") & (farm["lead_bin"] == "all")][
        ["farm", "rmse", "mae", "nrmse"]].round(1).to_string(index=False))


if __name__ == "__main__":
    main()

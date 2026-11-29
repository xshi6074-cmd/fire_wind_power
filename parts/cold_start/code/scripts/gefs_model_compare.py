"""GEFS-driven forecast model, same protocol as the teammate's base-fit stage.

Hourly origins, 24 hourly leads (v1; their 144 x 10 min is a later step),
train 2023-01..09, valid 09..11, test 11..12, GEFS availability init+7 h.
Scored with their `kp_basefit/score.py` (per-turbine, then farm equal weight).
"""

from __future__ import annotations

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
OUT = ROOT / "data" / "features"
RESULTS = ROOT / "results" / "block1" / "gefs_model"
AVAILABILITY_HOURS = 7
LEADS = np.arange(1, 25)
FEATURES = [
    "gfs_speed", "gfs_temp", "gfs_pres", "lead_hours",
    "target_hour", "target_month",
    "p_hist_1h", "p_hist_6h", "ws_hist_1h", "ws_hist_6h",
    "rated_kw", "hub_height", "rotor_diameter", "site_code",
]
TRAIN_END = pd.Timestamp("2023-09-01")
VALID_END = pd.Timestamp("2023-11-01")


def hourly_series(a: np.ndarray) -> np.ndarray:
    """433 10-min points (0..72 h) -> 73 hourly block means."""
    head = a[:432].reshape(72, 6).mean(axis=1)
    return np.r_[head, a[-1]]


def load_gefs() -> dict[str, dict[str, np.ndarray]]:
    out: dict[str, dict[str, np.ndarray]] = {}
    for path in sorted(GEFS.glob("*.npz")):
        day = path.stem
        z = np.load(path)
        out[day] = {
            f"{farm}|{k}": hourly_series(z[f"{farm}|{k}"])
            for farm in FARMS for k in ("speed", "temp", "pres")
        }
    return out


def gefs_matrix(gefs: dict, farm: str, origins: pd.DatetimeIndex) -> tuple[np.ndarray, np.ndarray]:
    """Return (n_origins, 24, 3) GEFS features and a validity mask."""
    n = len(origins)
    feats = np.full((n, 24, 3), np.nan, dtype=np.float32)
    init_days = np.where(origins.hour >= AVAILABILITY_HOURS,
                         origins.normalize(), origins.normalize() - pd.Timedelta(days=1))
    starts = np.asarray(((origins - pd.DatetimeIndex(init_days)) / pd.Timedelta(hours=1)).astype(int))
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


def build_rows(gefs: dict) -> pd.DataFrame:
    meta = site_metadata()
    hours = pd.date_range("2023-01-01", "2023-12-31 23:00", freq="h")
    frames = []
    for farm, cfg in FARMS.items():
        feats, ok = gefs_matrix(gefs, farm, hours)
        p_hour, ws_hour = {}, {}
        for tid in sorted({t for (f, t) in meta if f == farm}):
            part = pd.read_parquet(
                ROOT / "data" / "cleaned" / cfg["site"] / f"{cfg['site']}_10min_2023.parquet",
                columns=["timestamp_utc", "turbine_id", "p_clean_kw", "wind_speed_ms", "valid"],
            )
            part = part[(part.turbine_id == tid) & part.valid].set_index("timestamp_utc").sort_index()
            p_hour[tid] = (part["p_clean_kw"] / meta[(farm, tid)]["rated"]).resample("h").mean().reindex(hours)
            ws_hour[tid] = part["wind_speed_ms"].resample("h").mean().reindex(hours)

        for tid in p_hour:
            m = meta[(farm, tid)]
            p = p_hour[tid].to_numpy()
            ws = ws_hour[tid].to_numpy()
            p1 = pd.Series(p).shift(1).rolling(1).mean().to_numpy()
            p6 = pd.Series(p).shift(1).rolling(6).mean().to_numpy()
            w1 = pd.Series(ws).shift(1).rolling(1).mean().to_numpy()
            w6 = pd.Series(ws).shift(1).rolling(6).mean().to_numpy()
            origin_idx = np.arange(len(hours))[:, None]
            lead_idx = origin_idx + LEADS[None, :]
            inside = lead_idx < len(p)
            for k_i, lead in enumerate(LEADS):
                idx = origin_idx[:, 0] + lead
                valid = inside[:, k_i] & ok
                target_time = hours + pd.Timedelta(hours=int(lead))
                frames.append(pd.DataFrame({
                    "origin": hours[valid],
                    "farm": farm,
                    "turbine": tid,
                    "lead_hours": lead,
                    "y": p[idx[valid]],
                    "gfs_speed": feats[valid, k_i, 0],
                    "gfs_temp": feats[valid, k_i, 1],
                    "gfs_pres": feats[valid, k_i, 2],
                    "target_hour": target_time[valid].hour,
                    "target_month": target_time[valid].month,
                    "p_hist_1h": p1[valid],
                    "p_hist_6h": p6[valid],
                    "ws_hist_1h": w1[valid],
                    "ws_hist_6h": w6[valid],
                    "rated_kw": m["rated"],
                    "hub_height": m["hub"],
                    "rotor_diameter": 92.0 if m["model"] == "MM92" else 82.0,
                    "site_code": 0 if farm == "Kelmarsh" else 1,
                }))
    rows = pd.concat(frames, ignore_index=True)
    return rows.dropna(subset=["y", "gfs_speed", "p_hist_6h", "ws_hist_6h"])


def main() -> None:
    gefs = load_gefs()
    print(f"gefs days: {len(gefs)}")
    rows = build_rows(gefs)
    train = rows[rows.origin < TRAIN_END]
    valid = rows[(rows.origin >= TRAIN_END) & (rows.origin < VALID_END)]
    test = rows[rows.origin >= VALID_END].copy()
    print(f"rows train {len(train):,} valid {len(valid):,} test {len(test):,}")

    model = lgb.LGBMRegressor(
        n_estimators=1500, learning_rate=0.05, num_leaves=63,
        subsample=0.8, colsample_bytree=0.8, min_child_samples=60,
        random_state=0, n_jobs=4, verbose=-1,
    )
    model.fit(train[FEATURES], train["y"],
              eval_set=[(valid[FEATURES], valid["y"])], eval_metric="rmse",
              callbacks=[lgb.early_stopping(80, verbose=False)])
    def score_frame(frame: pd.DataFrame, method: str) -> pd.DataFrame:
        out = frame.copy()
        out["pred"] = model.predict(frame[FEATURES]) * frame["rated_kw"]
        out["obs"] = frame["y"] * frame["rated_kw"]
        out["valid_time"] = out["origin"] + pd.to_timedelta(out["lead_hours"], unit="h")
        out["target"] = "power"
        out["method"] = method
        out["label_valid"] = True
        return out[["target", "method", "farm", "turbine", "origin", "valid_time",
                    "lead_hours", "pred", "obs", "label_valid", "rated_kw"]].rename(
            columns={"rated_kw": "rated_power_kw"})

    preds = pd.concat([score_frame(valid, "lgbm_gefs_val"),
                       score_frame(test, "lgbm_gefs_test")], ignore_index=True)
    OUT.mkdir(parents=True, exist_ok=True)
    RESULTS.mkdir(parents=True, exist_ok=True)
    path = OUT / "_gefs_model_predictions.parquet"
    preds.to_parquet(path, index=False)
    cfg = load_config(str(TEAM_CODE / "kp_basefit" / "config.json"))
    write_outputs(cfg, path, RESULTS)
    farm = pd.read_csv(RESULTS / "metrics_farm.csv")
    print(farm[(farm["mask"] == "own_mask") & (farm["lead_bin"] == "all")][
        ["method", "farm", "rmse", "mae", "nrmse"]].round(1).to_string(index=False))


if __name__ == "__main__":
    main()

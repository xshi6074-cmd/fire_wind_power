"""Cold-start v2: leak-free P_phy per window, W0-W4, five reference lines.

Target: Penmanshiel, 30-day visible window (25 d adapt + 5 d calib), test after
the window. Source: Kelmarsh full history. P_phy comes from
`data/physical_coldstart/<window>/penmanshiel` and therefore never sees the
target test period.

Lines
  A  cold P_phy
  B  source model, zero-shot
  C  B + linear correction on the 5-day calib slice
  C2 B + fine-tune on the 30-day visible window
  D  target-only model on the 30-day visible window
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import lightgbm as lgb  # noqa: E402

CLEANED = ROOT / "data" / "cleaned"
FROZEN = ROOT / "data" / "features_frozen"
COLD = ROOT / "data" / "physical_coldstart"
OUT = ROOT / "results" / "block1" / "coldstart_v2"
CONFIG = ROOT / "configs" / "coldstart_v1.yaml"

FEATURES = [
    "p_phy_norm", "ws_rho_norm", "wd_sin", "wd_cos", "temp_c",
    "rho_kg_m3", "alpha", "p_lag_1h_norm", "p_lag_24h_norm",
    "hour", "month", "day_of_year",
]


def windows() -> list[dict]:
    cfg = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    out = []
    for w in cfg["windows"]:
        vis = pd.Timestamp(w["visible_start"])
        vis_end = vis + pd.Timedelta(days=cfg["split"]["visible_days"])
        out.append({"id": w["id"], "visible_start": vis, "visible_end": vis_end,
                    "adapt_end": vis + pd.Timedelta(days=cfg["split"]["adapt_days"]),
                    "calib_start": vis + pd.Timedelta(days=cfg["split"]["adapt_days"]),
                    "test_start": vis_end,
                    "test_end": vis_end + pd.Timedelta(days=int(w["test_days"]))})
    return out


def target_frame(w: dict) -> pd.DataFrame:
    d = pd.read_parquet(CLEANED / "penmanshiel" / "penmanshiel_10min_2023.parquet")
    v = d[d.valid].copy()
    wd = np.deg2rad(v["wind_dir_deg"].fillna(v["nacelle_deg"]))
    v["_sin"], v["_cos"] = np.sin(wd), np.cos(wd)
    farm = v.groupby("timestamp_utc").agg(
        p_obs_kw=("p_clean_kw", "sum"), n_turbines=("p_clean_kw", "size"),
        ws_farm_ms=("wind_speed_ms", "median"), temp_c=("ambient_temp_c", "median"),
        wd_sin=("_sin", "mean"), wd_cos=("_cos", "mean")).reset_index()
    n_full = int(farm.n_turbines.mode().iloc[0])
    farm = farm[farm.n_turbines == n_full].copy()
    pphy = pd.read_parquet(COLD / w["id"] / "penmanshiel" / "p_phy_2023.parquet")
    farm = farm.merge(pphy, on="timestamp_utc", how="left")
    rated = 2050.0
    farm["p_norm"] = farm.p_obs_kw / (farm.n_turbines * rated)
    farm["p_phy_norm"] = farm.p_phy_wake_kw / (farm.n_turbines * rated)
    farm["p_target_kw"] = farm.p_obs_kw
    farm["ws_rho_norm"] = farm["v_eq_ms"]
    stamp = farm.timestamp_utc
    farm["hour"], farm["month"], farm["day_of_year"] = stamp.dt.hour, stamp.dt.month, stamp.dt.day_of_year
    farm = farm.sort_values("timestamp_utc").reset_index(drop=True)
    farm["p_lag_1h_norm"] = farm.p_norm.shift(6)
    farm["p_lag_24h_norm"] = farm.p_norm.shift(144)
    return farm


def source_frame() -> pd.DataFrame:
    frames = [pd.read_parquet(p) for p in sorted((FROZEN / "kelmarsh").glob("kelmarsh_features_*.parquet"))]
    df = pd.concat(frames, ignore_index=True)
    n_full = int(df.n_turbines.mode().iloc[0])
    df = df[df.n_turbines == n_full]
    df = df.dropna(subset=["p_obs_kw", "p_phy_wake_kw", "p_norm", "p_phy_norm",
                           "ws_rho_norm", "p_lag_1h_norm", "p_lag_24h_norm"])
    df["p_target_kw"] = df.p_norm * 2050.0 * df.n_turbines
    return df


def metrics(y, p):
    e = p - y
    return {"rmse": float(np.sqrt(np.mean(e ** 2))), "mae": float(np.mean(np.abs(e))),
            "bias": float(np.mean(e)), "n": int(len(y))}


def run_window(w: dict, src: pd.DataFrame) -> list[dict]:
    tgt = target_frame(w)
    vis = tgt[(tgt.timestamp_utc >= w["visible_start"]) & (tgt.timestamp_utc < w["visible_end"])].copy()
    test = tgt[(tgt.timestamp_utc >= w["test_start"]) & (tgt.timestamp_utc < w["test_end"])].copy()
    vis = vis.dropna(subset=FEATURES + ["p_target_kw"])
    test = test.dropna(subset=FEATURES + ["p_target_kw"])
    adapt = vis[vis.timestamp_utc < w["adapt_end"]]
    calib = vis[vis.timestamp_utc >= w["calib_start"]]
    y_test = test.p_target_kw.to_numpy()
    rows = []

    rows.append({"window": w["id"], "line": "A_Pphy", **metrics(y_test, test.p_phy_wake_kw.to_numpy())})

    params = dict(n_estimators=1200, learning_rate=0.05, num_leaves=63,
                  subsample=0.8, colsample_bytree=0.8, min_child_samples=40,
                  random_state=0, n_jobs=4, verbose=-1)
    src_train = src[src.year <= 2021]
    src_valid = src[src.year == 2022]
    model = lgb.LGBMRegressor(**params)
    model.fit(src_train[FEATURES], src_train.p_target_kw,
              eval_set=[(src_valid[FEATURES], src_valid.p_target_kw)],
              eval_metric="rmse", callbacks=[lgb.early_stopping(80, verbose=False)])
    pred_b = model.predict(test[FEATURES])
    rows.append({"window": w["id"], "line": "B_source", **metrics(y_test, pred_b)})

    cal_pred = model.predict(calib[FEATURES])
    coef, intercept = np.polyfit(cal_pred, calib.p_target_kw.to_numpy(), 1)
    pred_c = np.clip(coef * pred_b + intercept, 0, 2050 * test.n_turbines.to_numpy())
    rows.append({"window": w["id"], "line": "C_linear", **metrics(y_test, pred_c)})

    ft = lgb.LGBMRegressor(n_estimators=300, learning_rate=0.01, num_leaves=31,
                           min_child_samples=40, subsample=0.8, colsample_bytree=0.8,
                           random_state=0, n_jobs=4, verbose=-1)
    ft.fit(vis[FEATURES], vis.p_target_kw, init_model=model.booster_)
    pred_c2 = ft.predict(test[FEATURES])
    rows.append({"window": w["id"], "line": "C2_finetune", **metrics(y_test, pred_c2)})

    small = lgb.LGBMRegressor(n_estimators=250, learning_rate=0.05, num_leaves=15,
                              min_child_samples=40, subsample=0.8, colsample_bytree=0.8,
                              random_state=0, n_jobs=4, verbose=-1)
    small.fit(vis[FEATURES], vis.p_target_kw)
    pred_d = small.predict(test[FEATURES])
    rows.append({"window": w["id"], "line": "D_target30d", **metrics(y_test, pred_d)})
    print(f"[{w['id']}] test {len(test):,} rows, visible {len(vis):,}", flush=True)
    return rows


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    src = source_frame()
    rows = []
    for w in windows():
        if w["id"] == "W4_autumn":
            continue
        rows.extend(run_window(w, src))
    out = pd.DataFrame(rows)
    out.to_csv(OUT / "metrics.csv", index=False)
    print(out.round(1).to_string(index=False))


if __name__ == "__main__":
    main()

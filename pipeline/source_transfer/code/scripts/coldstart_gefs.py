"""Cold start with GEFS weather: multi-seed and no-P_phy ablation.

Usage:
    python scripts/coldstart_gefs.py --seed 0
    python scripts/coldstart_gefs.py --seed 1 --no-phy
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import lightgbm as lgb  # noqa: E402

CLEANED = ROOT / "data" / "cleaned"
GEFS = ROOT / "data" / "raw" / "gefs_2023"
COLD = ROOT / "data" / "physical_coldstart_gefs"
COLD_WAKE = ROOT / "data" / "physical_coldstart_gefs_wake"
FROZEN = ROOT / "data" / "physical_frozen"
OUT = ROOT / "results" / "block1" / "coldstart_gefs"
CONFIG = ROOT / "configs" / "coldstart_v1.yaml"

BASE_FEATURES = ["p_phy_norm", "v_eq", "rho", "temp_c",
                 "p_lag_1h_norm", "p_lag_24h_norm",
                 "hour", "month", "day_of_year"]
RATED = 2050.0
ALPHA = 1.0 / 7.0


def windows() -> list[dict]:
    cfg = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    out = []
    for w in cfg["windows"]:
        vis = pd.Timestamp(w["visible_start"])
        vis_end = vis + pd.Timedelta(days=cfg["split"]["visible_days"])
        out.append({"id": w["id"], "visible_start": vis, "visible_end": vis_end,
                    "test_start": vis_end,
                    "test_end": vis_end + pd.Timedelta(days=int(w["test_days"]))})
    return out


def gefs_by_farm() -> dict[str, pd.DataFrame]:
    grid = pd.date_range("2023-01-01", "2023-12-31 23:50", freq="10min")
    data = {f: pd.DataFrame(index=grid, columns=["speed", "temp", "pres"], dtype=float)
            for f in ("Kelmarsh", "Penmanshiel")}
    for day in pd.date_range("2022-12-31", "2023-12-31", freq="D"):
        path = GEFS / f"{day:%Y-%m-%d}.npz"
        if not path.exists():
            continue
        z = np.load(path)
        start, end = day + pd.Timedelta(hours=7), day + pd.Timedelta(days=1, hours=7)
        stamp = grid[(grid >= start) & (grid < end)]
        idx = ((stamp - day) / pd.Timedelta(minutes=10)).astype(int)
        ok = idx < len(z["Kelmarsh|speed"])
        stamp, idx = stamp[ok], idx[ok]
        for farm in ("Kelmarsh", "Penmanshiel"):
            for key in ("speed", "temp", "pres"):
                data[farm].loc[stamp, key] = z[f"{farm}|{key}"][idx]
    return data


def hub_weather(df: pd.DataFrame, hub: float) -> pd.DataFrame:
    v_hub = df.speed.astype(float) * (hub / 80.0) ** ALPHA
    rho = (df.pres.astype(float) / (287.05 * (df.temp.astype(float) + 273.15))).clip(1.0, 1.4)
    out = pd.DataFrame(index=df.index)
    out["v_eq"] = v_hub * (rho / 1.225) ** (1 / 3)
    out["rho"] = rho
    out["temp_c"] = df.temp.astype(float)
    out["v80"] = df.speed.astype(float)
    out["alpha"] = ALPHA
    return out


def farm_frame(site: str, weather: pd.DataFrame, curve: pd.DataFrame,
               feats: list[str], factor: float = 1.0,
               phy_kw: pd.Series | None = None) -> pd.DataFrame:
    d = pd.read_parquet(CLEANED / site / f"{site}_10min_2023.parquet")
    v = d[d.valid].copy()
    farm = v.groupby("timestamp_utc").agg(
        p_obs_kw=("p_clean_kw", "sum"), n_turbines=("p_clean_kw", "size"),
        temp_scada=("ambient_temp_c", "median")).reset_index()
    n_full = int(farm.n_turbines.mode().iloc[0])
    farm = farm[farm.n_turbines == n_full].copy()
    farm = farm.set_index("timestamp_utc").join(weather, how="inner")
    if phy_kw is not None:
        farm = farm.join(phy_kw.rename("p_phy_override"), how="left")
        farm["p_phy_kw"] = farm["p_phy_override"]
    else:
        farm["p_phy_kw"] = np.interp(farm.v_eq, curve.ws_ms, curve.power_kw) * farm.n_turbines * factor
    farm["p_norm"] = farm.p_obs_kw / (farm.n_turbines * RATED)
    farm["p_phy_norm"] = farm.p_phy_kw / (farm.n_turbines * RATED)
    farm["p_target_kw"] = farm.p_obs_kw
    farm["delta_kw"] = farm.p_target_kw - farm.p_phy_kw
    farm = farm.reset_index().sort_values("timestamp_utc").reset_index(drop=True)
    farm["p_lag_1h_norm"] = farm.p_norm.shift(6)
    farm["p_lag_24h_norm"] = farm.p_norm.shift(144)
    farm["hour"] = farm.timestamp_utc.dt.hour
    farm["month"] = farm.timestamp_utc.dt.month
    farm["day_of_year"] = farm.timestamp_utc.dt.dayofyear
    return farm.dropna(subset=feats + ["p_target_kw"])


def metrics(y, p):
    e = p - y
    return {"rmse": float(np.sqrt(np.mean(e ** 2))), "mae": float(np.mean(np.abs(e))),
            "bias": float(np.mean(e)), "n": int(len(y))}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--no-phy", action="store_true")
    ap.add_argument("--residual", action="store_true")
    ap.add_argument("--wake", action="store_true")
    ap.add_argument("--calib", choices=["bias", "linear"], default="bias")
    args = ap.parse_args()
    drop_phy = args.no_phy or args.residual
    feats = [f for f in BASE_FEATURES if not (drop_phy and f == "p_phy_norm")]
    tag = f"seed{args.seed}" + ("_nophy" if args.no_phy else "") + ("_resid" if args.residual else "") + ("_wake" if args.wake else "")
    OUT.mkdir(parents=True, exist_ok=True)

    weather = gefs_by_farm()
    src_w = hub_weather(weather["Kelmarsh"], 78.5)
    src_curve = pd.read_parquet(FROZEN / "kelmarsh" / "power_curve.parquet")
    src_phy = None
    if args.wake:
        src_phy = pd.read_parquet(COLD_WAKE / "kelmarsh" / "p_phy_2023.parquet")["p_phy_wake_kw"]
    src = farm_frame("kelmarsh", src_w, src_curve, feats, phy_kw=src_phy)
    src = src[(src.timestamp_utc < "2023-09-01")]
    print(f"[{tag}] source rows {len(src):,}", flush=True)

    params = dict(n_estimators=1200, learning_rate=0.05, num_leaves=63,
                  subsample=0.8, colsample_bytree=0.8, min_child_samples=40,
                  random_state=args.seed, n_jobs=4, verbose=-1)
    model = lgb.LGBMRegressor(**params)
    target_col = "delta_kw" if args.residual else "p_target_kw"
    model.fit(src[feats], src[target_col],
              eval_set=[(src.tail(20000)[feats], src.tail(20000)[target_col])],
              eval_metric="rmse", callbacks=[lgb.early_stopping(80, verbose=False)])

    rows = []
    for w in windows():
        if w["id"] == "W4_autumn":
            continue
        tgt_w = hub_weather(weather["Penmanshiel"], 59.0)
        curve = pd.read_parquet(COLD / w["id"] / "penmanshiel" / "power_curve.parquet")
        if args.wake:
            tgt_phy = pd.read_parquet(
                COLD_WAKE / w["id"] / "penmanshiel" / "p_phy_2023.parquet")["p_phy_wake_kw"]
            frame = farm_frame("penmanshiel", tgt_w, curve, feats, phy_kw=tgt_phy)
            factor = 1.0
        else:
            frame = farm_frame("penmanshiel", tgt_w, curve, feats, factor=1.0)
            vis = frame[(frame.timestamp_utc >= w["visible_start"]) & (frame.timestamp_utc < w["visible_end"])]
            factor = float(np.clip(vis.p_obs_kw.sum() / vis.p_phy_kw.sum(), 0.8, 1.3))
            frame = farm_frame("penmanshiel", tgt_w, curve, feats, factor=factor)
        vis = frame[(frame.timestamp_utc >= w["visible_start"]) & (frame.timestamp_utc < w["visible_end"])]
        test = frame[(frame.timestamp_utc >= w["test_start"]) & (frame.timestamp_utc < w["test_end"])]
        y = test.p_target_kw.to_numpy()
        rows.append({"window": w["id"], "line": "A_Pphy_gefs", **metrics(y, test.p_phy_kw.to_numpy())})

        pred_b = model.predict(test[feats])
        if args.residual:
            pred_b = test.p_phy_kw.to_numpy() + pred_b
        rows.append({"window": w["id"], "line": "B_source", **metrics(y, pred_b)})
        calib = frame[(frame.timestamp_utc >= w["visible_end"] - pd.Timedelta(days=5)) &
                      (frame.timestamp_utc < w["visible_end"])]
        cal_pred = model.predict(vis[feats])
        if args.residual:
            cal_pred = vis.p_phy_kw.to_numpy() + cal_pred
        if args.calib == "bias":
            offset = float(np.mean(vis.p_target_kw.to_numpy() - cal_pred))
            pred_c = np.clip(pred_b + offset, 0, RATED * test.n_turbines.to_numpy())
        else:
            coef, intercept = np.polyfit(cal_pred, vis.p_target_kw.to_numpy(), 1)
            coef = float(np.clip(coef, 0.5, 1.5))
            pred_c = np.clip(coef * pred_b + intercept, 0, RATED * test.n_turbines.to_numpy())
        rows.append({"window": w["id"], "line": "C_linear", **metrics(y, pred_c)})
        ft = lgb.LGBMRegressor(n_estimators=300, learning_rate=0.01, num_leaves=31,
                               min_child_samples=40, subsample=0.8, colsample_bytree=0.8,
                               random_state=args.seed, n_jobs=4, verbose=-1)
        ft.fit(vis[feats], vis[target_col], init_model=model.booster_)
        pred_c2 = ft.predict(test[feats])
        if args.residual:
            pred_c2 = test.p_phy_kw.to_numpy() + pred_c2
            cal_c2 = ft.predict(vis[feats]) + vis.p_phy_kw.to_numpy()
            pred_c2 = pred_c2 + float(np.mean(vis.p_target_kw.to_numpy() - cal_c2))
        rows.append({"window": w["id"], "line": "C2_finetune", **metrics(y, pred_c2)})
        small = lgb.LGBMRegressor(n_estimators=250, learning_rate=0.05, num_leaves=15,
                                  min_child_samples=40, subsample=0.8, colsample_bytree=0.8,
                                  random_state=args.seed, n_jobs=4, verbose=-1)
        small.fit(vis[feats], vis[target_col])
        pred_d = small.predict(test[feats])
        if args.residual:
            pred_d = test.p_phy_kw.to_numpy() + pred_d
            cal_d = small.predict(vis[feats]) + vis.p_phy_kw.to_numpy()
            pred_d = pred_d + float(np.mean(vis.p_target_kw.to_numpy() - cal_d))
        rows.append({"window": w["id"], "line": "D_target30d", **metrics(y, pred_d)})
        print(f"[{tag}] {w['id']} factor {factor:.3f}, test {len(test):,}", flush=True)

    out = pd.DataFrame(rows)
    out["seed"] = args.seed
    out["no_phy"] = args.no_phy
    out["residual"] = args.residual
    out.to_csv(OUT / f"metrics_{tag}.csv", index=False)
    print(out.round(1).to_string(index=False))


if __name__ == "__main__":
    main()

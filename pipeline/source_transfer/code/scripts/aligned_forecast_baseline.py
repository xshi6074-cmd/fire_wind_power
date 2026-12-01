"""Protocol-aligned forecast baseline v0 (24 x 1 h).

Mirrors the teammate's setup as far as our data allows:
  - hourly origins, 24 h horizon (they use 144 x 10 min; v0 is 24 x 1 h)
  - per-turbine scoring, then equal-weight farm average, lead-time bins
  - 2023 split: train Jan-Sep, valid Sep-Nov, test Nov-Dec
  - weather is ERA5 (perfect-weather proxy, NOT GEFS) - numbers are an upper
    bound relative to their real-forecast setup.

Outputs
-------
data/features/_aligned_forecast_metrics.csv
data/features/_aligned_forecast_predictions.parquet
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import lightgbm as lgb

ROOT = Path(__file__).resolve().parents[1]
CLEANED = ROOT / "data" / "cleaned"
PHYSICAL = ROOT / "data" / "physical"
RAW = ROOT / "data" / "raw" / "era5"
OUT = ROOT / "data" / "features"

SITES = {
    "kelmarsh": {"rated": 2050.0, "hub": 78.5, "rotor": 92.0, "code": 0},
    "penmanshiel": {"rated": 2050.0, "hub": 59.0, "rotor": 82.0, "code": 1},
}
LEADS = np.arange(1, 25)
TRAIN_END = pd.Timestamp("2023-09-01")
VALID_END = pd.Timestamp("2023-11-01")
TEST_END = pd.Timestamp("2024-01-01")

FEATURES = [
    "v_hub", "wd_sin", "wd_cos", "rho", "lead_hours", "target_hour",
    "target_month", "p_hist_1h", "p_hist_6h", "ws_hist_1h", "ws_hist_6h",
    "rated_kw", "hub_height", "rotor_diameter", "site_code",
]


def site_frames(site: str) -> tuple[pd.DataFrame, dict]:
    cleaned = pd.read_parquet(
        CLEANED / site / f"{site}_10min_2023.parquet",
        columns=["timestamp_utc", "turbine_id", "p_clean_kw", "wind_speed_ms", "valid"],
    )
    cleaned = cleaned[cleaned["valid"]].dropna(subset=["p_clean_kw", "wind_speed_ms"])
    calib = json.loads((PHYSICAL / site / "calibration.json").read_text(encoding="utf-8"))
    return cleaned, calib


def hourly_weather(site: str, calib: dict) -> pd.DataFrame:
    w = pd.read_parquet(RAW / f"openmeteo_{site}_2016_2024.parquet")
    w = w[(w["timestamp_utc"] >= "2023-01-01") & (w["timestamp_utc"] < "2024-01-01")]
    w = w.set_index("timestamp_utc").sort_index()
    w["v_hub"] = calib["slope"] * w["ws100_ms"] + calib["intercept"]
    w["rho"] = w["pressure_pa"] / (287.05 * (w["temp_c"] + 273.15))
    return w


def build_rows(site: str) -> pd.DataFrame:
    cleaned, calib = site_frames(site)
    weather = hourly_weather(site, calib)
    cfg = SITES[site]
    hours = pd.date_range("2023-01-01", "2023-12-31 23:00", freq="h")

    frames = []
    for tid, part in cleaned.groupby("turbine_id"):
        part = part.set_index("timestamp_utc").sort_index()
        p_h = (part["p_clean_kw"] / cfg["rated"]).resample("h").mean().reindex(hours)
        ws_h = part["wind_speed_ms"].resample("h").mean().reindex(hours)
        p1 = p_h.rolling(1).mean()
        p6 = p_h.rolling(6).mean()
        w1 = ws_h.rolling(1).mean()
        w6 = ws_h.rolling(6).mean()

        for lead in LEADS:
            target_time = hours + pd.Timedelta(hours=int(lead))
            y = p_h.shift(-int(lead))
            v = weather["v_hub"].reindex(target_time).to_numpy()
            wd = np.deg2rad(weather["wd100_deg"].reindex(target_time).to_numpy())
            rho = weather["rho"].reindex(target_time).to_numpy()
            frame = pd.DataFrame(
                {
                    "origin": hours,
                    "turbine_id": tid,
                    "site": site,
                    "lead_hours": lead,
                    "y": y.to_numpy(),
                    "v_hub": v,
                    "wd_sin": np.sin(wd),
                    "wd_cos": np.cos(wd),
                    "rho": rho,
                    "target_hour": target_time.hour,
                    "target_month": target_time.month,
                    "p_hist_1h": p1.to_numpy(),
                    "p_hist_6h": p6.to_numpy(),
                    "ws_hist_1h": w1.to_numpy(),
                    "ws_hist_6h": w6.to_numpy(),
                    "rated_kw": cfg["rated"],
                    "hub_height": cfg["hub"],
                    "rotor_diameter": cfg["rotor"],
                    "site_code": cfg["code"],
                }
            )
            frames.append(frame)
    rows = pd.concat(frames, ignore_index=True)
    rows = rows.dropna(subset=["y", "v_hub", "p_hist_6h", "ws_hist_6h"])
    return rows


def split(rows: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    train = rows[rows["origin"] < TRAIN_END]
    valid = rows[(rows["origin"] >= TRAIN_END) & (rows["origin"] < VALID_END)]
    test = rows[(rows["origin"] >= VALID_END) & (rows["origin"] < TEST_END)]
    return train, valid, test


def add_baselines(df: pd.DataFrame, curves: dict) -> pd.DataFrame:
    df = df.copy()
    df["pred_persist"] = df["p_hist_1h"]
    v = df["v_hub"].to_numpy()
    pred = np.empty(len(df))
    for site, curve in curves.items():
        m = (df["site"] == site).to_numpy()
        if m.any():
            pred[m] = np.interp(v[m], curve["ws_ms"], curve["power_kw"]) / SITES[site]["rated"]
    df["pred_curve"] = pred
    return df


def metrics(df: pd.DataFrame, pred_col: str) -> dict:
    err = (df[pred_col].to_numpy() - df["y"].to_numpy()) * df["rated_kw"].to_numpy()
    return {
        "rmse": float(np.sqrt(np.mean(err ** 2))),
        "mae": float(np.mean(np.abs(err))),
        "bias": float(np.mean(err)),
    }


def main() -> None:
    curves = {
        s: pd.read_parquet(PHYSICAL / s / "power_curve.parquet") for s in SITES
    }
    all_rows = pd.concat([build_rows(s) for s in SITES], ignore_index=True)
    train, valid, test = split(all_rows)
    print(f"rows train {len(train):,} valid {len(valid):,} test {len(test):,}")

    params = dict(
        n_estimators=1500, learning_rate=0.05, num_leaves=63,
        subsample=0.8, colsample_bytree=0.8, min_child_samples=60,
        random_state=0, n_jobs=4, verbose=-1,
    )
    model = lgb.LGBMRegressor(**params)
    model.fit(
        train[FEATURES], train["y"],
        eval_set=[(valid[FEATURES], valid["y"])],
        eval_metric="rmse",
        callbacks=[lgb.early_stopping(80, verbose=False)],
    )
    test = test.copy()
    test["pred_lgbm"] = model.predict(test[FEATURES])
    test = add_baselines(test, curves)

    rows = []
    bins = {"all": (0, 24), "1-6h": (1, 6), "7-12h": (7, 12), "13-24h": (13, 24)}
    for name, (lo, hi) in bins.items():
        sub = test[(test["lead_hours"] >= lo) & (test["lead_hours"] <= hi)]
        for site in SITES:
            sub_site = sub[sub["site"] == site]
            for pred in ["pred_persist", "pred_curve", "pred_lgbm"]:
                per_turbine = []
                for tid, g in sub_site.groupby("turbine_id"):
                    if len(g) < 50:
                        continue
                    err = (g[pred] - g["y"]) * g["rated_kw"]
                    per_turbine.append(np.sqrt(np.mean(err ** 2)))
                rows.append(
                    {
                        "site": site,
                        "horizon": name,
                        "model": pred.replace("pred_", ""),
                        "rmse": float(np.mean(per_turbine)),
                        "n_turbines": len(per_turbine),
                    }
                )

    out = pd.DataFrame(rows)
    out.to_csv(OUT / "_aligned_forecast_metrics.csv", index=False)
    test[["site", "turbine_id", "origin", "lead_hours", "y", "pred_persist",
          "pred_curve", "pred_lgbm"]].to_parquet(
        OUT / "_aligned_forecast_predictions.parquet", index=False
    )
    print(out.round(1).to_string(index=False))


if __name__ == "__main__":
    main()

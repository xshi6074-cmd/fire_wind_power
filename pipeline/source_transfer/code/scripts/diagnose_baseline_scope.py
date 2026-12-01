"""诊断：现有基线到底在量什么。

背景：`data/features/_baseline_metrics.csv` 里 Kelmarsh LGBM RMSE 491.7 kW，而队友
同场的逐机 RMSE 是 272～332 kW。两者不是一个任务，本脚本把差距拆开量化。

四个变体（同一划分 train<=2020 / valid 2021 / test>=2022，同一 LightGBM 参数）：

    nowcast_full   现在的 12 特征（含目标时刻实测机舱风 ws_farm_ms、目标时刻 ERA5 驱动的 P_phy）
    no_ws_farm     去掉实测风，只留 P_phy + ERA5 + 日历
    no_physical    再去掉 P_phy，只留 ERA5 100 m 风 + 日历（"知道目标时刻天气"的最弱档）
    lag24h         全部天气特征换成 24 h 前的值（无预报信息，≈ 前日同刻）

输出同时给三种口径，避免再混：
    rmse_farm_kw        场站总功率 RMSE（现有 CSV 的口径）
    nrmse_farm          ÷ 场站装机容量
    rmse_turbine_eq_kw  ÷ sqrt(N)，把场站误差近似折回单机（误差独立假设下的等价量）

用法：
    python scripts/diagnose_baseline_scope.py [--sites kelmarsh penmanshiel]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
FEATURES = ROOT / "data" / "features"

BASE_COLS = [
    "p_phy_wake_kw", "p_phy_nw_kw", "ws_farm_ms", "ws100_ms",
    "wd_sin", "wd_cos", "temp_c", "rho_kg_m3", "alpha",
    "hour", "month", "day_of_year",
]
PHYS_COLS = ["p_phy_wake_kw", "p_phy_nw_kw"]
WEATHER_COLS = ["ws_farm_ms", "p_phy_wake_kw", "p_phy_nw_kw", "ws100_ms",
                "wd_sin", "wd_cos", "temp_c", "rho_kg_m3", "alpha"]

PARAMS = dict(
    n_estimators=1200, learning_rate=0.05, num_leaves=63,
    subsample=0.8, colsample_bytree=0.8, min_child_samples=40,
    random_state=0, n_jobs=4, verbose=-1,
)


def load(site: str) -> pd.DataFrame:
    frames = [pd.read_parquet(p) for p in sorted((FEATURES / site).glob(f"{site}_features_*.parquet"))]
    df = pd.concat(frames, ignore_index=True)
    n_full = int(df["n_turbines"].mode().iloc[0])
    df = df[df["n_turbines"] == n_full]
    return df.dropna(subset=["p_obs_kw", "p_phy_wake_kw"]).sort_values("timestamp_utc").reset_index(drop=True)


def lagged(df: pd.DataFrame, hours: int) -> pd.DataFrame:
    """把天气列换成 hours 小时前的值（容差 10 min，缺测返回 NaN）。"""
    src = df[["timestamp_utc"] + WEATHER_COLS].copy()
    src["timestamp_utc"] = src["timestamp_utc"] + pd.Timedelta(hours=hours)
    out = pd.merge_asof(
        df, src, on="timestamp_utc", direction="backward",
        tolerance=pd.Timedelta("10min"), suffixes=("", "_lag"),
    )
    for col in WEATHER_COLS:
        out[col] = out[f"{col}_lag"]
    return out


def score(df: pd.DataFrame, cols: list[str], tag: str) -> dict:
    train = df[df["year"] <= 2020]
    valid = df[df["year"] == 2021]
    test = df[df["year"] >= 2022]
    usable = [c for c in cols if c in df.columns and test[c].notna().any()]
    model = lgb.LGBMRegressor(**PARAMS)
    model.fit(train[usable], train["p_obs_kw"],
              eval_set=[(valid[usable], valid["p_obs_kw"])],
              eval_metric="rmse", callbacks=[lgb.early_stopping(80, verbose=False)])
    pred = model.predict(test[usable])
    y = test["p_obs_kw"].to_numpy()
    err = pred - y
    rmse = float(np.sqrt(np.mean(err ** 2)))
    n_turb = float(test["n_turbines"].iloc[0])
    rated = float(test["rated_kw"].iloc[0])
    return {
        "variant": tag,
        "n_train": len(train),
        "n_test": len(test),
        "rmse_farm_kw": round(rmse, 1),
        "mae_farm_kw": round(float(np.mean(np.abs(err))), 1),
        "bias_farm_kw": round(float(np.mean(err)), 1),
        "r2": round(float(1 - np.sum(err ** 2) / np.sum((y - y.mean()) ** 2)), 4),
        "nrmse_farm": round(rmse / (n_turb * rated), 4),
        "rmse_turbine_eq_kw": round(rmse / np.sqrt(n_turb), 1),
        "n_turbines": int(n_turb),
    }


def run(site: str) -> list[dict]:
    df = load(site)
    print(f"[{site}] rows {len(df):,}  years {df['year'].min()}–{df['year'].max()}", flush=True)
    lag = lagged(df, 24)
    rows = [
        score(df, BASE_COLS, "nowcast_full"),
        score(df, [c for c in BASE_COLS if c != "ws_farm_ms"], "no_ws_farm"),
        score(df, [c for c in BASE_COLS if c not in PHYS_COLS + ["ws_farm_ms"]], "no_physical"),
        score(lag.dropna(subset=["ws_farm_ms"]), [c for c in BASE_COLS], "lag24h"),
    ]
    for r in rows:
        r["site"] = site
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sites", nargs="+", default=["kelmarsh", "penmanshiel"])
    args = parser.parse_args()

    rows = []
    for site in args.sites:
        rows.extend(run(site))
    out = pd.DataFrame(rows)[
        ["site", "variant", "n_turbines", "n_train", "n_test", "rmse_farm_kw", "mae_farm_kw",
         "bias_farm_kw", "r2", "nrmse_farm", "rmse_turbine_eq_kw"]
    ]
    path = FEATURES / "_baseline_scope.csv"
    out.to_csv(path, index=False)
    print(out.to_string(index=False))
    print(f"\n写出 {path.relative_to(ROOT)}")


if __name__ == "__main__":
    main()

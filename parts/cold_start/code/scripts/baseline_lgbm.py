"""Baseline: physical prior vs LightGBM direct vs LightGBM residual.

Temporal split per site: train <= 2021, validate 2021, test >= 2022.
Only timestamps with the full turbine set are used.

Usage: python scripts/baseline_lgbm.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import lightgbm as lgb

ROOT = Path(__file__).resolve().parents[1]
FEATURES = ROOT / "data" / "features"

FEATURE_COLS = [
    "p_phy_wake_kw", "p_phy_nw_kw", "ws_farm_ms", "ws100_ms",
    "wd_sin", "wd_cos", "temp_c", "rho_kg_m3", "alpha",
    "hour", "month", "day_of_year",
]


def load(site: str) -> pd.DataFrame:
    frames = []
    for path in sorted((FEATURES / site).glob(f"{site}_features_*.parquet")):
        frames.append(pd.read_parquet(path))
    df = pd.concat(frames, ignore_index=True)
    # keep only the site's full turbine set (drops 2024 Penmanshiel = 5 turbines)
    n_full = int(df["n_turbines"].mode().iloc[0])
    df = df[df["n_turbines"] == n_full]
    return df.dropna(subset=["p_obs_kw", "p_phy_wake_kw"]).copy()


def metrics(y: np.ndarray, pred: np.ndarray) -> dict:
    err = pred - y
    return {
        "rmse": float(np.sqrt(np.mean(err ** 2))),
        "mae": float(np.mean(np.abs(err))),
        "bias": float(np.mean(err)),
        "r2": float(1 - np.sum(err ** 2) / np.sum((y - y.mean()) ** 2)),
    }


def run_site(site: str) -> list[dict]:
    df = load(site)
    train = df[df["year"] <= 2020]
    valid = df[df["year"] == 2021]
    test = df[df["year"] >= 2022]
    print(f"[{site}] train {len(train):,} valid {len(valid):,} test {len(test):,}")

    rows = []
    base_test = metrics(test["p_obs_kw"].to_numpy(), test["p_phy_wake_kw"].to_numpy())
    rows.append({"site": site, "model": "P_phy", **base_test})

    params = dict(
        n_estimators=1200, learning_rate=0.05, num_leaves=63,
        subsample=0.8, colsample_bytree=0.8, min_child_samples=40,
        random_state=0, n_jobs=4, verbose=-1,
    )

    direct = lgb.LGBMRegressor(**params)
    direct.fit(
        train[FEATURE_COLS], train["p_obs_kw"],
        eval_set=[(valid[FEATURE_COLS], valid["p_obs_kw"])],
        eval_metric="rmse",
        callbacks=[lgb.early_stopping(80, verbose=False)],
    )
    pred = direct.predict(test[FEATURE_COLS])
    rows.append({"site": site, "model": "LGBM_direct", **metrics(test["p_obs_kw"].to_numpy(), pred)})

    train_res = train["delta_kw"]
    residual = lgb.LGBMRegressor(**params)
    residual.fit(
        train[FEATURE_COLS], train_res,
        eval_set=[(valid[FEATURE_COLS], valid["delta_kw"])],
        eval_metric="rmse",
        callbacks=[lgb.early_stopping(80, verbose=False)],
    )
    pred_res = test["p_phy_wake_kw"] + residual.predict(test[FEATURE_COLS])
    rows.append({"site": site, "model": "P_phy+LGBM_residual",
                 **metrics(test["p_obs_kw"].to_numpy(), pred_res)})

    preds = test[["site", "timestamp_utc", "p_obs_kw", "p_phy_wake_kw"]].copy()
    preds["p_pred_kw"] = pred_res
    return rows, preds


def main() -> None:
    rows = []
    all_preds = []
    for site in ["kelmarsh", "penmanshiel"]:
        site_rows, preds = run_site(site)
        rows.extend(site_rows)
        all_preds.append(preds)
    out = pd.DataFrame(rows)
    out.to_csv(FEATURES / "_baseline_metrics.csv", index=False)
    pd.concat(all_preds, ignore_index=True).to_parquet(
        FEATURES / "_baseline_test_predictions.parquet", index=False
    )
    print(out.round(1).to_string(index=False))


if __name__ == "__main__":
    main()

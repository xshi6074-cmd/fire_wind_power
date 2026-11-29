"""Baseline: physical prior vs LightGBM direct vs LightGBM residual.

Two feature sets:
  --legal   forecast-legal covariates only (no target-time SCADA wind, adds
            power lags and the density-equivalent wind); P_phy comes from the
            frozen training-period calibration.
  default   the original nowcast feature set (kept for comparison).

Temporal split per site: train <= 2020, validate 2021, test >= 2022.
Only timestamps with the full turbine set are used.

Usage:
    python scripts/baseline_lgbm.py --legal --features-root data/features_frozen
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import lightgbm as lgb

ROOT = Path(__file__).resolve().parents[1]

NOWCAST_COLS = [
    "p_phy_wake_kw", "p_phy_nw_kw", "ws_farm_ms", "ws100_ms",
    "wd_sin", "wd_cos", "temp_c", "rho_kg_m3", "alpha",
    "hour", "month", "day_of_year",
]
LEGAL_COLS = [
    "p_phy_wake_kw", "p_phy_nw_kw", "ws100_ms", "ws_rho_norm",
    "wd_sin", "wd_cos", "temp_c", "rho_kg_m3", "alpha",
    "p_lag_1h_norm", "p_lag_24h_norm",
    "hour", "month", "day_of_year",
]


def load(site: str, root: Path, cols: list[str]) -> pd.DataFrame:
    frames = []
    for path in sorted((root / site).glob(f"{site}_features_*.parquet")):
        frames.append(pd.read_parquet(path))
    df = pd.concat(frames, ignore_index=True)
    # keep only the site's full turbine set (drops 2024 Penmanshiel = 5 turbines)
    n_full = int(df["n_turbines"].mode().iloc[0])
    df = df[df["n_turbines"] == n_full]
    df = df.dropna(subset=["p_obs_kw", "p_phy_wake_kw", *cols]).copy()
    return df.sort_values("timestamp_utc")


def metrics(y: np.ndarray, pred: np.ndarray) -> dict:
    err = pred - y
    return {
        "rmse": float(np.sqrt(np.mean(err ** 2))),
        "mae": float(np.mean(np.abs(err))),
        "bias": float(np.mean(err)),
        "r2": float(1 - np.sum(err ** 2) / np.sum((y - y.mean()) ** 2)),
    }


def run_site(site: str, root: Path, cols: list[str]) -> tuple[list[dict], pd.DataFrame]:
    df = load(site, root, cols)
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
        train[cols], train["p_obs_kw"],
        eval_set=[(valid[cols], valid["p_obs_kw"])],
        eval_metric="rmse",
        callbacks=[lgb.early_stopping(80, verbose=False)],
    )
    pred = direct.predict(test[cols])
    rows.append({"site": site, "model": "LGBM_direct", **metrics(test["p_obs_kw"].to_numpy(), pred)})

    residual = lgb.LGBMRegressor(**params)
    residual.fit(
        train[cols], train["delta_kw"],
        eval_set=[(valid[cols], valid["delta_kw"])],
        eval_metric="rmse",
        callbacks=[lgb.early_stopping(80, verbose=False)],
    )
    pred_res = test["p_phy_wake_kw"].to_numpy() + residual.predict(test[cols])
    rows.append({"site": site, "model": "P_phy+LGBM_residual",
                 **metrics(test["p_obs_kw"].to_numpy(), pred_res)})

    preds = test[["site", "timestamp_utc", "p_obs_kw", "p_phy_wake_kw"]].copy()
    preds["p_pred_kw"] = pred_res
    return rows, preds


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--features-root", default=str(ROOT / "data" / "features"))
    ap.add_argument("--legal", action="store_true")
    ap.add_argument("--no-lags", action="store_true",
                    help="legal features without the power lags (ablation)")
    args = ap.parse_args()
    root = Path(args.features_root)
    if args.legal:
        cols = [c for c in LEGAL_COLS if not c.startswith("p_lag")] if args.no_lags else LEGAL_COLS
        tag = "legal_nolag" if args.no_lags else "legal"
    else:
        cols = NOWCAST_COLS
        tag = "nowcast"

    rows = []
    all_preds = []
    for site in ["kelmarsh", "penmanshiel"]:
        site_rows, preds = run_site(site, root, cols)
        rows.extend(site_rows)
        all_preds.append(preds)
    out = pd.DataFrame(rows)
    metrics_path = root / f"_baseline_metrics_{tag}.csv"
    out.to_csv(metrics_path, index=False)
    pd.concat(all_preds, ignore_index=True).to_parquet(
        root / f"_baseline_test_predictions_{tag}.parquet", index=False
    )
    print(out.round(1).to_string(index=False))
    print(f"saved {metrics_path}")


if __name__ == "__main__":
    main()

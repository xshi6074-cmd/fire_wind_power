"""First cold-start experiment: Kelmarsh -> Penmanshiel.

Target (Penmanshiel) only has a 30-day window (2021-12) before the test period
(2022-2023).  Source (Kelmarsh) has full history.

Lines
-----
A  physics         : P_phy * (30-day obs/phy ratio)
B  source only     : LGBM trained on Kelmarsh (normalised), applied to target
C  source + 30d    : B, then a linear correction fitted on the 30-day window
D  target 30d only : small LGBM trained on Penmanshiel 30 days

Everything is modelled in per-unit (power / (n_turbines * rated)) so the two
farms are comparable; metrics are reported back in kW.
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
    "p_phy_norm", "p_phy_nw_norm", "ws_farm_ms", "ws100_ms",
    "wd_sin", "wd_cos", "temp_c", "rho_kg_m3", "alpha",
    "hour", "month", "day_of_year",
]
COLD_START = ("2021-12-01", "2021-12-31")


def load_site(site: str) -> pd.DataFrame:
    frames = [pd.read_parquet(p) for p in sorted((FEATURES / site).glob(f"{site}_features_*.parquet"))]
    df = pd.concat(frames, ignore_index=True)
    n_full = int(df["n_turbines"].mode().iloc[0])
    df = df[df["n_turbines"] == n_full].copy()
    df["p_phy_nw_norm"] = df["p_phy_nw_kw"] / (df["n_turbines"] * df["rated_kw"])
    df["scale_kw"] = df["n_turbines"] * df["rated_kw"]
    return df.dropna(subset=["p_obs_kw", "p_phy_wake_kw", "p_norm"])


def metrics(y: np.ndarray, pred: np.ndarray) -> dict:
    err = pred - y
    return {
        "rmse": float(np.sqrt(np.mean(err ** 2))),
        "mae": float(np.mean(np.abs(err))),
        "bias": float(np.mean(err)),
        "r2": float(1 - np.sum(err ** 2) / np.sum((y - y.mean()) ** 2)),
    }


def main() -> None:
    src = load_site("kelmarsh")
    tgt = load_site("penmanshiel")

    start, end = COLD_START
    cold = tgt[(tgt["timestamp_utc"] >= start) & (tgt["timestamp_utc"] <= end)]
    test = tgt[tgt["year"] >= 2022]
    print(f"source {len(src):,} | target cold {len(cold):,} | target test {len(test):,}")

    y_test_kw = test["p_obs_kw"].to_numpy()
    scale = test["scale_kw"].to_numpy()
    rows = []

    # A: physics + 30-day scalar calibration
    factor = float(cold["p_obs_kw"].sum() / cold["p_phy_wake_kw"].sum())
    pred_a = test["p_phy_wake_kw"].to_numpy() * factor
    rows.append({"model": "A P_phy + 30d factor", **metrics(y_test_kw, pred_a)})
    print(f"A factor={factor:.3f}")

    # B: source model, no target data
    src_train = src[src["year"] <= 2020]
    src_valid = src[src["year"] == 2021]
    params = dict(
        n_estimators=1200, learning_rate=0.05, num_leaves=63,
        subsample=0.8, colsample_bytree=0.8, min_child_samples=40,
        random_state=0, n_jobs=4, verbose=-1,
    )
    source_model = lgb.LGBMRegressor(**params)
    source_model.fit(
        src_train[FEATURE_COLS], src_train["p_norm"],
        eval_set=[(src_valid[FEATURE_COLS], src_valid["p_norm"])],
        eval_metric="rmse",
        callbacks=[lgb.early_stopping(80, verbose=False)],
    )
    pred_b_norm = source_model.predict(test[FEATURE_COLS])
    pred_b = pred_b_norm * scale
    rows.append({"model": "B source only", **metrics(y_test_kw, pred_b)})

    # C: source + linear correction on the 30-day cold window
    cold_pred = source_model.predict(cold[FEATURE_COLS]) * cold["scale_kw"].to_numpy()
    coef, intercept = np.polyfit(cold_pred, cold["p_obs_kw"].to_numpy(), 1)
    pred_c = np.clip(coef * pred_b + intercept, 0, scale)
    rows.append({"model": "C source + 30d linear", **metrics(y_test_kw, pred_c)})
    print(f"C linear: {coef:.2f} * pred {intercept:+.0f} kW")

    # C2: continue training the source model on the 30-day window
    finetune = lgb.LGBMRegressor(
        n_estimators=300, learning_rate=0.01, num_leaves=31,
        min_child_samples=40, subsample=0.8, colsample_bytree=0.8,
        random_state=0, n_jobs=4, verbose=-1,
    )
    finetune.fit(cold[FEATURE_COLS], cold["p_norm"], init_model=source_model.booster_)
    pred_c2 = finetune.predict(test[FEATURE_COLS]) * scale
    rows.append({"model": "C2 source + 30d finetune", **metrics(y_test_kw, pred_c2)})

    # D: target-only small model on 30 days
    small = lgb.LGBMRegressor(
        n_estimators=250, learning_rate=0.05, num_leaves=15,
        min_child_samples=40, subsample=0.8, colsample_bytree=0.8,
        random_state=0, n_jobs=4, verbose=-1,
    )
    small.fit(cold[FEATURE_COLS], cold["p_norm"])
    pred_d = small.predict(test[FEATURE_COLS]) * scale
    rows.append({"model": "D target 30d only", **metrics(y_test_kw, pred_d)})

    out = pd.DataFrame(rows)
    out.to_csv(FEATURES / "_coldstart_metrics.csv", index=False)
    print(out.round(1).to_string(index=False))


if __name__ == "__main__":
    main()

"""Block 1 / Phase 4: feature table for downstream models (2/3/4/5).

Joins the cleaned SCADA (per turbine) with the physical baseline (farm level)
into one row per 10-minute timestamp and site:

    p_obs_kw        sum of P_clean over the turbines reporting that timestamp
    p_phy_nw_kw     no-wake physical expectation
    p_phy_wake_kw   Jensen/FLORIS physical expectation
    delta_kw        p_obs - p_phy_wake (what the data model has to learn)
    ...

Usage
-----
    python -m src.block1.features --site all --years 2016-2024
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[2]
CLEANED = ROOT / "data" / "cleaned"
PHYSICAL = ROOT / "data" / "physical"
FEATURES = ROOT / "data" / "features"
CONFIG = ROOT / "configs"

FLAG_COLS = [
    "l1_nan", "l1_unavailable",
    "l2_negative", "l2_over_rated", "l2_ws_invalid", "l2_power_ws_mismatch",
    "l2_yaw_mismatch", "l2_stuck", "l2_icing",
    "l3_curve_outlier", "l3_underperform_day", "l3_curtailment",
]


def load_params() -> dict:
    return yaml.safe_load((CONFIG / "turbine_params.yaml").read_text(encoding="utf-8"))


def farm_frame(site: str, year: int, physical_root: Path = PHYSICAL) -> pd.DataFrame:
    cleaned = pd.read_parquet(CLEANED / site / f"{site}_10min_{year}.parquet")
    valid = cleaned[cleaned["valid"]].copy()

    wd_rad = np.deg2rad(valid["wind_dir_deg"].fillna(valid["nacelle_deg"]))
    valid["_sin"] = np.sin(wd_rad)
    valid["_cos"] = np.cos(wd_rad)

    agg = {
        "p_obs_kw": ("p_clean_kw", "sum"),
        "n_turbines": ("p_clean_kw", "size"),
        "ws_farm_ms": ("wind_speed_ms", "median"),
        "wd_sin": ("_sin", "mean"),
        "wd_cos": ("_cos", "mean"),
        "temp_c": ("ambient_temp_c", "median"),
    }
    for flag in FLAG_COLS:
        agg[f"frac_{flag}"] = (flag, "mean")
    farm = valid.groupby("timestamp_utc").agg(**agg).reset_index()
    farm["wd_farm_deg"] = (np.degrees(np.arctan2(farm.pop("wd_sin"), farm.pop("wd_cos"))) % 360)

    pphy = pd.read_parquet(physical_root / site / f"{site}_p_phy_{year}.parquet")
    farm = farm.merge(pphy, on="timestamp_utc", how="left")
    return farm


def build(site: str, year: int, params: dict, overwrite: bool,
          physical_root: Path = PHYSICAL, out_root: Path = FEATURES) -> None:
    out_dir = out_root / site
    out_dir.mkdir(parents=True, exist_ok=True)
    target = out_dir / f"{site}_features_{year}.parquet"
    if target.exists() and not overwrite:
        print(f"  [skip] {target.name}")
        return

    rated = float(params[site]["rated_power"])
    farm = farm_frame(site, year, physical_root)
    farm["site"] = site
    farm["year"] = year
    farm["rated_kw"] = rated

    farm["p_norm"] = farm["p_obs_kw"] / (farm["n_turbines"] * rated)
    farm["p_phy_norm"] = farm["p_phy_wake_kw"] / (farm["n_turbines"] * rated)
    farm["delta_kw"] = farm["p_obs_kw"] - farm["p_phy_wake_kw"]
    farm["delta_norm"] = farm["delta_kw"] / (farm["n_turbines"] * rated)
    farm["delta_nw_kw"] = farm["p_obs_kw"] - farm["p_phy_nw_kw"]

    stamp = farm["timestamp_utc"]
    farm["hour"] = stamp.dt.hour
    farm["month"] = stamp.dt.month
    farm["day_of_year"] = stamp.dt.day_of_year
    farm["wd_sin"] = np.sin(np.deg2rad(farm["wd_farm_deg"]))
    farm["wd_cos"] = np.cos(np.deg2rad(farm["wd_farm_deg"]))

    # Leak-free forecast covariates: lags use only past observations, and the
    # density-equivalent wind comes from the frozen physical layer.
    farm = farm.sort_values("timestamp_utc").reset_index(drop=True)
    farm["p_lag_1h_norm"] = farm["p_norm"].shift(6)
    farm["p_lag_24h_norm"] = farm["p_norm"].shift(144)
    farm["ws_rho_norm"] = farm.get("v_eq_ms")

    front = ["site", "year", "timestamp_utc", "n_turbines", "rated_kw",
             "p_obs_kw", "p_phy_nw_kw", "p_phy_wake_kw", "delta_kw", "delta_nw_kw",
             "p_norm", "p_phy_norm", "delta_norm",
             "p_lag_1h_norm", "p_lag_24h_norm", "ws_rho_norm"]
    rest = [c for c in farm.columns if c not in front]
    farm = farm[front + rest]

    farm.to_parquet(target, index=False, compression="snappy")
    cov = farm["p_phy_wake_kw"].notna().mean()
    print(f"  -> {target.name}: {len(farm):,} rows, p_phy coverage {cov:.1%}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--site", choices=["kelmarsh", "penmanshiel", "all"], default="all")
    parser.add_argument("--years", default="2016-2024")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--physical-root", default=str(PHYSICAL),
                        help="P_phy root, e.g. data/physical_frozen")
    parser.add_argument("--out-root", default=str(FEATURES),
                        help="feature output root, e.g. data/features_frozen")
    args = parser.parse_args(argv)

    years: list[int] = []
    for part in args.years.split(","):
        if "-" in part:
            lo, hi = part.split("-")
            years.extend(range(int(lo), int(hi) + 1))
        else:
            years.append(int(part))

    params = load_params()
    sites = ["kelmarsh", "penmanshiel"] if args.site == "all" else [args.site]
    physical_root = Path(args.physical_root)
    out_root = Path(args.out_root)
    for site in sites:
        for year in sorted(years):
            build(site, year, params, args.overwrite, physical_root, out_root)


if __name__ == "__main__":
    main()

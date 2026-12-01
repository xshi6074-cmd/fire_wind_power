"""Build P_phy with parameters frozen on the training period (leak-free).

The existing `data/physical` artefacts fit the power curve, the ERA5->hub
calibration and the power bias factor on 2016-2024, i.e. including the test
years.  This script repeats the same physical pipeline but fits every learned
parameter on years <= --fit-through and then applies the frozen parameters to
all years.

Outputs go to data/physical_frozen/<site>/ so the original artefacts are kept.

Usage:
    python scripts/build_p_phy_frozen.py --site all --fit-through 2020
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.block1 import physical as ph  # noqa: E402

CLEANED = ROOT / "data" / "cleaned"
FROZEN = ROOT / "data" / "physical_frozen"


def year_paths(site: str, years: list[int]) -> list[Path]:
    return [CLEANED / site / f"{site}_10min_{y}.parquet" for y in years
            if (CLEANED / site / f"{site}_10min_{y}.parquet").exists()]


def fit_curve_years(site: str, phys: dict, years: list[int],
                    dewake: pd.DataFrame | None = None) -> pd.DataFrame:
    cfg = phys["curve"]
    frames = [pd.read_parquet(p, columns=["wind_speed_ms", "wind_dir_deg", "p_clean_kw", "valid"])
              for p in year_paths(site, years)]
    df = pd.concat(frames, ignore_index=True)
    df = df[df["valid"] & df["p_clean_kw"].notna() & df["wind_speed_ms"].notna()]
    df = df[(df["wind_speed_ms"] >= 0) & (df["wind_speed_ms"] <= 30)]
    v = df["wind_speed_ms"].to_numpy()

    if dewake is not None:
        f_loss, _, _ = ph.table_interpolators(dewake)
        wd = np.nan_to_num(df["wind_dir_deg"].to_numpy(), nan=0.0) % 360
        loss = np.clip(f_loss(np.column_stack([wd, np.clip(v, 0, 25)])), 0.0, 0.6)
        v = v / np.maximum(1 - loss, 0.1) ** (1.0 / 3.0)

    edges = np.arange(0, 30 + cfg["bin_ms"], cfg["bin_ms"])
    centers = edges[:-1] + cfg["bin_ms"] / 2
    binned = pd.cut(v, bins=edges, labels=centers, include_lowest=True)
    stat = cfg.get("stat", "mean")
    grouped = pd.DataFrame({"bin": binned, "p": df["p_clean_kw"].to_numpy()}).groupby(
        "bin", observed=True)["p"].agg([stat, "size"])
    grouped = grouped[grouped["size"] >= cfg["min_samples"]]
    curve = grouped[stat].reindex(centers).interpolate(limit_direction="both")
    curve = np.maximum.accumulate(curve.to_numpy())
    out = pd.DataFrame({"ws_ms": centers, "power_kw": curve})
    out["n_samples"] = grouped["size"].reindex(centers).fillna(0).astype(int).to_numpy()
    return out


def calibrate_years(site: str, weather: pd.DataFrame, table: pd.DataFrame,
                    years: list[int]) -> dict:
    frames = [pd.read_parquet(p, columns=["timestamp_utc", "wind_speed_ms", "wind_dir_deg", "valid"])
              for p in year_paths(site, years)]
    scada = pd.concat(frames, ignore_index=True)
    scada = scada[scada["valid"]].dropna(subset=["wind_speed_ms"])

    f_loss, _, _ = ph.table_interpolators(table)
    wd = np.nan_to_num(scada["wind_dir_deg"].to_numpy(), nan=0.0) % 360
    ws = np.clip(scada["wind_speed_ms"].to_numpy(), 0, 25)
    loss = np.clip(f_loss(np.column_stack([wd, ws])), 0.0, 0.6)
    v_free = ws / np.maximum(1 - loss, 0.1) ** (1.0 / 3.0)

    scada = scada.assign(v_free=v_free, hour=scada["timestamp_utc"].dt.floor("h"))
    farm = scada.groupby("hour")["v_free"].median().rename("v_free")
    joined = farm.to_frame().join(weather[["ws100_ms"]], how="inner").dropna()
    slope, intercept = np.polyfit(joined["ws100_ms"], joined["v_free"], 1)
    return {
        "site": site,
        "slope": float(np.clip(slope, 0.3, 1.8)),
        "intercept": float(np.clip(intercept, -2.0, 4.0)),
        "n_hours": int(len(joined)),
        "fit_years": [min(years), max(years)],
        "window_days": None,
    }


def build_site(site: str, fit_years: list[int], years: list[int], overwrite: bool) -> None:
    phys, turbines = ph.load_config()
    out_dir = FROZEN / site
    out_dir.mkdir(parents=True, exist_ok=True)
    curve_path = out_dir / "power_curve.parquet"
    table_path = out_dir / "wake_table.parquet"
    if not overwrite and curve_path.exists() and table_path.exists():
        print(f"[{site}] frozen curve/table exist, reuse")
        curve = pd.read_parquet(curve_path)
        table = pd.read_parquet(table_path)
    else:
        curve0 = fit_curve_years(site, phys, fit_years)
        table0 = ph.build_wake_table(site, phys, turbines, curve0)
        curve = fit_curve_years(site, phys, fit_years, dewake=table0)
        table = ph.build_wake_table(site, phys, turbines, curve)
        curve.to_parquet(curve_path, index=False)
        table.to_parquet(table_path, index=False)

    weather = ph.load_weather(site)
    calib = calibrate_years(site, weather, table, fit_years)
    calib["hub_height"] = turbines[site]["hub_height"]

    probe_year = 2019 if 2019 in fit_years else fit_years[0]
    probe_table = ph._table_for_year(site, probe_year, phys, turbines, curve, out_dir)
    probe = ph.build_p_phy(site, probe_year, calib, probe_table)
    obs = ph._farm_obs(site, probe_year)
    joined = probe.set_index("timestamp_utc").join(obs, how="inner").dropna(
        subset=["p_obs_kw", "p_phy_wake_kw"])
    factor = float(np.clip(joined["p_obs_kw"].mean() / joined["p_phy_wake_kw"].mean(), 0.8, 1.3))
    calib["bias_factor"] = round(factor, 4)
    (out_dir / "calibration.json").write_text(pd.Series(calib).to_json(indent=2), encoding="utf-8")
    print(f"[{site}] frozen calibration: {calib['slope']:.3f}*era5 {calib['intercept']:+.3f}, "
          f"factor {factor:.3f}, fit years {fit_years[0]}-{fit_years[-1]}")

    rows = []
    for year in years:
        target = out_dir / f"{site}_p_phy_{year}.parquet"
        if target.exists() and not overwrite:
            continue
        year_table = ph._table_for_year(site, year, phys, turbines, curve, out_dir)
        pphy = ph.build_p_phy(site, year, calib, year_table)
        pphy.to_parquet(target, index=False)
        row = ph.p_phy_summary(site, year, pphy)
        rows.append(row)
        print(f"  {site} {year}: phy {row['phy_wake_mean_kw']:.0f} vs obs {row['obs_mean_kw']:.0f} kW, "
              f"RMSE {row['rmse_kw']:.0f}")
    if rows:
        pd.DataFrame(rows).sort_values(["site", "year"]).to_csv(
            out_dir / "_summary.csv", index=False)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--site", choices=["kelmarsh", "penmanshiel", "all"], default="all")
    ap.add_argument("--fit-through", type=int, default=2020)
    ap.add_argument("--years", default="2016-2024")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    years = []
    for part in args.years.split(","):
        lo, hi = part.split("-") if "-" in part else (part, part)
        years.extend(range(int(lo), int(hi) + 1))
    fit_years = [y for y in years if y <= args.fit_through]
    sites = ["kelmarsh", "penmanshiel"] if args.site == "all" else [args.site]
    for site in sites:
        build_site(site, fit_years, years, args.overwrite)


if __name__ == "__main__":
    main()

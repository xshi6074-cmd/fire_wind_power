"""Block 1 / Phase 3: physical baseline (Jensen wake model).

Products under ``data/physical/<site>/``:

1. ``power_curve.parquet`` — turbine power curve fitted on **freestream** wind:
   the nacelle wind is de-waked with the Jensen table before binning, so the
   curve no longer contains the average wake loss (avoids double counting).
2. ``wake_table.parquet`` — farm power on a (wind direction x wind speed) grid
   from PyWake NOJ with the real layout, plus the no-wake reference and the
   wake loss fraction.  Tables are also built for turbine subsets when a year
   only has part of the farm (e.g. Penmanshiel 2024 = WT11-15).
3. ``<site>_p_phy_<year>.parquet`` — time series driven by the ERA5-derived
   weather series, with density and shear correction.

Usage
-----
    python -m src.block1.physical wake-table --site all
    python -m src.block1.physical p-phy --site all --years 2016-2024
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy.interpolate import RegularGridInterpolator

ROOT = Path(__file__).resolve().parents[2]
CLEANED = ROOT / "data" / "cleaned"
PHYSICAL = ROOT / "data" / "physical"
CONFIG = ROOT / "configs"


def load_config() -> tuple[dict, dict]:
    phys = yaml.safe_load((CONFIG / "physical.yaml").read_text(encoding="utf-8"))
    turbines = yaml.safe_load((CONFIG / "turbine_params.yaml").read_text(encoding="utf-8"))
    return phys, turbines


# --------------------------------------------------------------------------- #
# wake table
# --------------------------------------------------------------------------- #
def _layout(site_cfg: dict, ids: list[str] | None = None) -> tuple[np.ndarray, np.ndarray]:
    rows = site_cfg["layout"]
    if ids is not None:
        rows = [r for r in rows if r["id"] in set(ids)]
    x = np.array([r["x"] for r in rows], dtype=float)
    y = np.array([r["y"] for r in rows], dtype=float)
    return x, y


def table_interpolators(table: pd.DataFrame):
    """Return (f_loss, f_wake, f_nw) on the (wd, ws) grid."""
    wd_grid = np.sort(table["wd_deg"].unique())
    ws_grid = np.sort(table["ws_ms"].unique())
    wake = table.pivot(index="wd_deg", columns="ws_ms", values="p_wake_kw").to_numpy()
    nw = table.pivot(index="wd_deg", columns="ws_ms", values="p_nw_kw").to_numpy()
    with np.errstate(divide="ignore", invalid="ignore"):
        loss = np.where(nw > 0, 1 - wake / nw, 0.0)
    kw = dict(bounds_error=False, fill_value=None)
    return (
        RegularGridInterpolator((wd_grid, ws_grid), loss, **kw),
        RegularGridInterpolator((wd_grid, ws_grid), wake, **kw),
        RegularGridInterpolator((wd_grid, ws_grid), nw, **kw),
    )


def build_wake_table(
    site: str,
    phys: dict,
    turbines: dict,
    curve: pd.DataFrame,
    ids: list[str] | None = None,
) -> pd.DataFrame:
    from py_wake import NOJ
    from py_wake.site import UniformSite
    from py_wake.wind_turbines import WindTurbine
    from py_wake.wind_turbines.power_ct_functions import PowerCtTabular

    cfg = phys["wake"]
    site_cfg = turbines[site]
    x, y = _layout(site_cfg, ids)
    n_turbines = len(x)

    ws_curve = curve["ws_ms"].to_numpy()
    power_w = curve["power_kw"].to_numpy() * 1e3
    ct = np.full_like(ws_curve, 0.8)
    wt = WindTurbine(
        site_cfg["model"],
        site_cfg["rotor_diameter"],
        site_cfg["hub_height"],
        PowerCtTabular(ws_curve, power_w, "W", ct),
    )

    wd = np.arange(0, 360, cfg["wd_step_deg"], dtype=float)
    ws = np.arange(0, cfg["ws_max_ms"] + cfg["ws_step_ms"] / 2, cfg["ws_step_ms"], dtype=float)
    model = NOJ(UniformSite(p_wd=[1], ti=0.06), wt, k=cfg["k"])
    sim = model(x, y, wd=wd, ws=ws)
    p_wake = sim.Power.sum("wt").values  # (wd, ws), W

    p_nw = np.tile(np.interp(ws, ws_curve, power_w) * n_turbines, (len(wd), 1))
    table = pd.DataFrame(
        {
            "wd_deg": np.repeat(wd, len(ws)),
            "ws_ms": np.tile(ws, len(wd)),
            "p_wake_kw": (p_wake / 1e3).ravel(),
            "p_nw_kw": (p_nw / 1e3).ravel(),
        }
    )
    table["wake_loss"] = (
        1 - table["p_wake_kw"] / table["p_nw_kw"].replace(0, np.nan)
    ).fillna(0.0)
    return table


# --------------------------------------------------------------------------- #
# curve
# --------------------------------------------------------------------------- #
def fit_curve(site: str, phys: dict, dewake: pd.DataFrame | None = None) -> pd.DataFrame:
    """Median power per freestream wind bin (de-waked when a table is given)."""
    cfg = phys["curve"]
    frames = []
    for path in sorted((CLEANED / site).glob("*.parquet")):
        frames.append(
            pd.read_parquet(
                path, columns=["wind_speed_ms", "wind_dir_deg", "p_clean_kw", "valid"]
            )
        )
    df = pd.concat(frames, ignore_index=True)
    df = df[df["valid"] & df["p_clean_kw"].notna() & df["wind_speed_ms"].notna()]
    df = df[(df["wind_speed_ms"] >= 0) & (df["wind_speed_ms"] <= 30)]
    v = df["wind_speed_ms"].to_numpy()

    if dewake is not None:
        f_loss, _, _ = table_interpolators(dewake)
        wd = np.nan_to_num(df["wind_dir_deg"].to_numpy(), nan=0.0) % 360
        loss = np.clip(f_loss(np.column_stack([wd, np.clip(v, 0, 25)])), 0.0, 0.6)
        v = v / np.maximum(1 - loss, 0.1) ** (1.0 / 3.0)

    edges = np.arange(0, 30 + cfg["bin_ms"], cfg["bin_ms"])
    centers = edges[:-1] + cfg["bin_ms"] / 2
    binned = pd.cut(v, bins=edges, labels=centers, include_lowest=True)
    stat = cfg.get("stat", "mean")
    grouped = pd.DataFrame({"bin": binned, "p": df["p_clean_kw"].to_numpy()}).groupby(
        "bin", observed=True
    )["p"].agg([stat, "size"])
    grouped = grouped[grouped["size"] >= cfg["min_samples"]]

    curve = grouped[stat].reindex(centers).interpolate(limit_direction="both")
    curve = np.maximum.accumulate(curve.to_numpy())
    out = pd.DataFrame({"ws_ms": centers, "power_kw": curve})
    out["n_samples"] = grouped["size"].reindex(centers).fillna(0).astype(int).to_numpy()
    return out


def energy_weighted_loss(site: str, table: pd.DataFrame) -> float:
    frames = []
    for path in sorted((CLEANED / site).glob("*.parquet"))[:3]:
        frames.append(
            pd.read_parquet(path, columns=["wind_speed_ms", "wind_dir_deg", "valid"])
        )
    df = pd.concat(frames, ignore_index=True)
    df = df[df["valid"] & df["wind_speed_ms"].notna() & df["wind_dir_deg"].notna()]
    if len(df) > 400_000:
        df = df.sample(400_000, random_state=0)
    f_loss, f_wake, f_nw = table_interpolators(table)
    wd = df["wind_dir_deg"].to_numpy() % 360
    ws = np.clip(df["wind_speed_ms"].to_numpy(), 0, 25)
    points = np.column_stack([wd, ws])
    return float(1 - f_wake(points).sum() / f_nw(points).sum())


def process_wake(site: str, phys: dict, turbines: dict, overwrite: bool) -> None:
    out_dir = PHYSICAL / site
    out_dir.mkdir(parents=True, exist_ok=True)
    curve_path = out_dir / "power_curve.parquet"
    table_path = out_dir / "wake_table.parquet"
    if not overwrite and curve_path.exists() and table_path.exists():
        print(f"  [skip] {site} outputs exist")
        return

    # pass 0: curve from nacelle wind, wake table; pass 1: de-wake, refit
    curve0 = fit_curve(site, phys)
    table0 = build_wake_table(site, phys, turbines, curve0)
    curve1 = fit_curve(site, phys, dewake=table0)
    table1 = build_wake_table(site, phys, turbines, curve1)

    curve1.to_parquet(curve_path, index=False)
    table1.to_parquet(table_path, index=False)
    loss = energy_weighted_loss(site, table1)
    print(
        f"[{site}] {len(table1):,} grid points, "
        f"energy-weighted wake loss = {loss:.1%} -> {table_path.name}"
    )


# --------------------------------------------------------------------------- #
# P_phy
# --------------------------------------------------------------------------- #
def load_weather(site: str) -> pd.DataFrame:
    path = ROOT / "data" / "raw" / "era5" / f"openmeteo_{site}_2016_2024.parquet"
    if not path.exists():
        raise FileNotFoundError(
            f"{path} 不存在；先跑 python -m src.block1.download openmeteo"
        )
    df = pd.read_parquet(path)
    return df.rename(columns={"timestamp_utc": "hour"}).set_index("hour").sort_index()


def calibrate(site: str, weather: pd.DataFrame, table: pd.DataFrame,
              days: int | None = None) -> dict:
    """Map ERA5 100 m wind directly to the de-waked hub-height freestream wind.

    The fit already contains the average shear between 100 m and hub height, so
    ``build_p_phy`` must not apply a second shear factor.
    """
    frames = []
    for path in sorted((CLEANED / site).glob("*.parquet")):
        frames.append(
            pd.read_parquet(
                path, columns=["timestamp_utc", "wind_speed_ms", "wind_dir_deg", "valid"]
            )
        )
    scada = pd.concat(frames, ignore_index=True)
    scada = scada[scada["valid"]].dropna(subset=["wind_speed_ms"])
    start = scada["timestamp_utc"].min()
    if days is not None:
        end = start + pd.Timedelta(days=days)
        scada = scada[(scada["timestamp_utc"] >= start) & (scada["timestamp_utc"] < end)]

    f_loss, _, _ = table_interpolators(table)
    wd = np.nan_to_num(scada["wind_dir_deg"].to_numpy(), nan=0.0) % 360
    ws = np.clip(scada["wind_speed_ms"].to_numpy(), 0, 25)
    loss = np.clip(f_loss(np.column_stack([wd, ws])), 0.0, 0.6)
    v_free = ws / np.maximum(1 - loss, 0.1) ** (1.0 / 3.0)

    scada = scada.assign(v_free=v_free, hour=scada["timestamp_utc"].dt.floor("h"))
    farm = scada.groupby("hour")["v_free"].median().rename("v_free")
    joined = farm.to_frame().join(weather[["ws100_ms"]], how="inner").dropna()
    slope, intercept = np.polyfit(joined["ws100_ms"], joined["v_free"], 1)
    slope = float(np.clip(slope, 0.3, 1.8))
    intercept = float(np.clip(intercept, -2.0, 4.0))
    return {
        "site": site,
        "slope": slope,
        "intercept": intercept,
        "n_hours": int(len(joined)),
        "window_start": str(start),
        "window_days": days,
    }


def build_p_phy(site: str, year: int, calib: dict, table: pd.DataFrame) -> pd.DataFrame:
    weather = load_weather(site)
    cleaned = pd.read_parquet(
        CLEANED / site / f"{site}_10min_{year}.parquet",
        columns=["timestamp_utc"],
    )
    stamp = cleaned.drop_duplicates().copy()
    stamp["hour"] = stamp["timestamp_utc"].dt.floor("h")
    stamp = stamp.merge(
        weather[["ws10_ms", "ws100_ms", "wd100_deg", "temp_c", "pressure_pa"]],
        left_on="hour", right_index=True, how="left",
    )

    ws100 = np.clip(calib["slope"] * stamp["ws100_ms"].to_numpy() + calib["intercept"],
                    0.0, None)
    ws10 = stamp["ws10_ms"].to_numpy()
    with np.errstate(divide="ignore", invalid="ignore"):
        alpha = np.log(np.maximum(ws100, 1e-6) / np.maximum(ws10, 1e-6)) / np.log(10.0)
    alpha = np.clip(np.where(np.isfinite(alpha), alpha, 0.14), 0.0, 0.5)

    # calibration already maps ERA5 100 m to hub-height freestream; do not
    # apply the log-law shear a second time.
    v_hub = ws100.copy()

    temp_k = stamp["temp_c"].to_numpy() + 273.15
    rho = np.clip(stamp["pressure_pa"].to_numpy() / (287.05 * temp_k), 1.0, 1.4)
    v_eq = v_hub * (rho / 1.225) ** (1.0 / 3.0)

    wd = stamp["wd100_deg"].to_numpy() % 360.0
    points = np.column_stack([wd, np.clip(v_eq, 0.0, 25.0)])
    _, f_wake, f_nw = table_interpolators(table)
    factor = float(calib.get("bias_factor", 1.0))
    p_wake = f_wake(points) * factor
    p_nw = f_nw(points) * factor

    out = pd.DataFrame(
        {
            "timestamp_utc": stamp["timestamp_utc"],
            "p_phy_nw_kw": p_nw,
            "p_phy_wake_kw": p_wake,
            "wake_loss": 1 - p_wake / np.where(p_nw > 0, p_nw, np.nan),
            "v_hub_ms": v_hub,
            "v_eq_ms": v_eq,
            "rho_kg_m3": rho,
            "alpha": alpha,
            "ws100_ms": ws100,
            "wd100_deg": wd,
        }
    )
    out["wake_loss"] = out["wake_loss"].fillna(0.0)
    return out


def _farm_obs(site: str, year: int) -> pd.Series:
    cleaned = pd.read_parquet(
        CLEANED / site / f"{site}_10min_{year}.parquet",
        columns=["timestamp_utc", "p_clean_kw", "valid"],
    )
    return (
        cleaned[cleaned["valid"]]
        .groupby("timestamp_utc")["p_clean_kw"].sum(min_count=1)
        .rename("p_obs_kw")
    )


def p_phy_summary(site: str, year: int, pphy: pd.DataFrame) -> dict:
    cleaned = pd.read_parquet(
        CLEANED / site / f"{site}_10min_{year}.parquet",
        columns=["timestamp_utc", "p_clean_kw", "valid"],
    )
    farm = (
        cleaned[cleaned["valid"]]
        .groupby("timestamp_utc")
        .agg(p_obs_kw=("p_clean_kw", "sum"), n_turbines=("p_clean_kw", "size"))
    )
    # compare only when the whole farm (or the whole available subset) reports;
    # otherwise the observed sum covers fewer turbines than the wake table.
    n_full = int(farm["n_turbines"].max())
    farm = farm[farm["n_turbines"] == n_full]
    merged = pphy.set_index("timestamp_utc").join(farm, how="inner").dropna(
        subset=["p_obs_kw", "p_phy_wake_kw"]
    )
    err = merged["p_phy_wake_kw"] - merged["p_obs_kw"]
    return {
        "site": site,
        "year": year,
        "hours": len(merged),
        "n_turbines": n_full,
        "obs_mean_kw": round(float(merged["p_obs_kw"].mean()), 1),
        "phy_wake_mean_kw": round(float(merged["p_phy_wake_kw"].mean()), 1),
        "phy_nw_mean_kw": round(float(pphy["p_phy_nw_kw"].mean()), 1),
        "bias_kw": round(float(err.mean()), 1),
        "rmse_kw": round(float(np.sqrt((err ** 2).mean())), 1),
        "corr": round(float(merged["p_phy_wake_kw"].corr(merged["p_obs_kw"])), 3),
        "wake_loss_mean": round(float(pphy["wake_loss"].mean()), 4),
    }


def _table_for_year(site: str, year: int, phys: dict, turbines: dict,
                    curve: pd.DataFrame, out_dir: Path) -> pd.DataFrame:
    """Pick the wake table matching the turbines actually present that year."""
    cleaned = pd.read_parquet(
        CLEANED / site / f"{site}_10min_{year}.parquet", columns=["turbine_id"]
    )
    ids = sorted(cleaned["turbine_id"].unique().tolist())
    full_ids = sorted(r["id"] for r in turbines[site]["layout"])
    if ids == full_ids:
        return pd.read_parquet(out_dir / "wake_table.parquet")

    tag = f"{len(ids)}wt"
    path = out_dir / f"wake_table_{tag}.parquet"
    if not path.exists():
        table = build_wake_table(site, phys, turbines, curve, ids=ids)
        table.to_parquet(path, index=False)
        print(f"  [table] {site} subset {tag}: {ids} -> {path.name}")
    return pd.read_parquet(path)


def build_p_phy_all(site: str, years: list[int], overwrite: bool) -> None:
    phys, turbines = load_config()
    out_dir = PHYSICAL / site
    if not (out_dir / "wake_table.parquet").exists():
        raise FileNotFoundError(f"{out_dir/'wake_table.parquet'} 不存在；先跑 wake-table")
    curve = pd.read_parquet(out_dir / "power_curve.parquet")
    table = pd.read_parquet(out_dir / "wake_table.parquet")

    weather = load_weather(site)
    calib = calibrate(site, weather, table)
    calib["hub_height"] = turbines[site]["hub_height"]

    # One full year of observations is used to remove the residual power bias
    # (hourly-mean NWP misses sub-hourly variability).  The factor is stored in
    # calibration.json; a cold-start deployment would refit it on its 30 days.
    probe_year = 2019 if 2019 in years else years[0]
    probe_table = _table_for_year(site, probe_year, phys, turbines, curve, out_dir)
    probe = build_p_phy(site, probe_year, calib, probe_table)
    obs = _farm_obs(site, probe_year)
    joined = probe.set_index("timestamp_utc").join(obs, how="inner").dropna(
        subset=["p_obs_kw", "p_phy_wake_kw"]
    )
    factor = float(np.clip(joined["p_obs_kw"].mean() / joined["p_phy_wake_kw"].mean(),
                           0.8, 1.3))
    calib["bias_factor"] = round(factor, 4)
    (out_dir / "calibration.json").write_text(
        pd.Series(calib).to_json(indent=2), encoding="utf-8"
    )
    print(f"[{site}] calibration: {calib['slope']:.3f} * era5_100m "
          f"{calib['intercept']:+.3f}, power factor {factor:.3f} "
          f"(n={calib['n_hours']})")

    rows = []
    for year in years:
        target = out_dir / f"{site}_p_phy_{year}.parquet"
        if target.exists() and not overwrite:
            print(f"  [skip] {target.name}")
            continue
        year_table = _table_for_year(site, year, phys, turbines, curve, out_dir)
        pphy = build_p_phy(site, year, calib, year_table)
        pphy.to_parquet(target, index=False)
        row = p_phy_summary(site, year, pphy)
        rows.append(row)
        print(f"  -> {target.name}: phy {row['phy_wake_mean_kw']:.0f} kW vs "
              f"obs {row['obs_mean_kw']:.0f} kW, RMSE {row['rmse_kw']:.0f} kW, "
              f"corr {row['corr']:.3f}")

    if rows:
        summary_path = PHYSICAL / "_summary.csv"
        summary = pd.DataFrame(rows)
        if summary_path.exists():
            old = pd.read_csv(summary_path)
            summary = pd.concat([old, summary], ignore_index=True)
            summary = summary.drop_duplicates(["site", "year"], keep="last")
        summary.sort_values(["site", "year"]).to_csv(summary_path, index=False)


def build_floris_table(site: str, phys: dict, turbines: dict, curve: pd.DataFrame,
                       ids: list[str] | None = None, chunk: int = 400) -> pd.DataFrame:
    """Same grid as the Jensen table, but with FLORIS GCH (Gauss wake)."""
    import floris
    import yaml
    from floris import FlorisModel

    site_cfg = turbines[site]
    x, y = _layout(site_cfg, ids)
    n_turbines = len(x)
    ws_curve = curve["ws_ms"].to_numpy()
    power_kw = curve["power_kw"].to_numpy()

    base = yaml.safe_load(
        (Path(floris.__file__).parent / "default_inputs.yaml").read_text(encoding="utf-8")
    )
    turbine = {
        "turbine_type": f"{site_cfg['model']}_custom",
        "hub_height": site_cfg["hub_height"],
        "rotor_diameter": site_cfg["rotor_diameter"],
        "TSR": 8.0,
        "operation_model": "simple",
        "power_thrust_table": {
            "ref_air_density": 1.225,
            "ref_tilt": 0.0,
            "cosine_loss_exponent_yaw": 1.88,
            "cosine_loss_exponent_tilt": 1.88,
            "wind_speed": ws_curve.tolist(),
            "power": power_kw.tolist(),
            "thrust_coefficient": np.full_like(ws_curve, 0.8).tolist(),
        },
    }
    base["farm"] = {"layout_x": x.tolist(), "layout_y": y.tolist(),
                    "turbine_type": [turbine]}

    wd_grid = np.arange(0, 360, phys["wake"]["wd_step_deg"], dtype=float)
    ws_grid = np.arange(0, phys["wake"]["ws_max_ms"] + phys["wake"]["ws_step_ms"] / 2,
                        phys["wake"]["ws_step_ms"], dtype=float)
    wd_flat = np.repeat(wd_grid, len(ws_grid))
    ws_flat = np.tile(ws_grid, len(wd_grid))
    p_wake = np.empty_like(wd_flat)

    for start in range(0, len(wd_flat), chunk):
        sl = slice(start, start + chunk)
        n = len(wd_flat[sl])
        cfg = dict(base)
        cfg["flow_field"] = dict(base["flow_field"])
        cfg["flow_field"].update(
            {
                "air_density": 1.225,
                "wind_directions": wd_flat[sl].tolist(),
                "wind_speeds": ws_flat[sl].tolist(),
                "turbulence_intensities": [0.06] * n,
                "wind_shear": 0.0,
            }
        )
        model = FlorisModel(cfg)
        model.run()
        p_wake[sl] = model.get_farm_power()

    # FLORIS returns NaN at zero wind speed; the farm power there is zero.
    p_wake = np.where(np.isnan(p_wake) & (ws_flat < 0.1), 0.0, p_wake)

    p_nw = np.interp(ws_flat, ws_curve, power_kw) * n_turbines
    table = pd.DataFrame(
        {
            "wd_deg": wd_flat,
            "ws_ms": ws_flat,
            "p_wake_kw": p_wake / 1e3,
            "p_nw_kw": p_nw,
        }
    )
    table["wake_loss"] = (
        1 - table["p_wake_kw"] / table["p_nw_kw"].replace(0, np.nan)
    ).fillna(0.0)
    return table


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p_wake = sub.add_parser("wake-table", help="fit curves and build NOJ wake table")
    p_wake.add_argument("--site", choices=["kelmarsh", "penmanshiel", "all"], default="all")
    p_wake.add_argument("--overwrite", action="store_true")

    p_flo = sub.add_parser("floris-table", help="build the same table with FLORIS GCH")
    p_flo.add_argument("--site", choices=["kelmarsh", "penmanshiel", "all"], default="all")
    p_flo.add_argument("--overwrite", action="store_true")

    p_phy = sub.add_parser("p-phy", help="build P_phy time series from the wake table")
    p_phy.add_argument("--site", choices=["kelmarsh", "penmanshiel", "all"], default="all")
    p_phy.add_argument("--years", default="2016-2024")
    p_phy.add_argument("--overwrite", action="store_true")

    args = parser.parse_args(argv)
    phys, turbines = load_config()

    if args.command == "wake-table":
        sites = ["kelmarsh", "penmanshiel"] if args.site == "all" else [args.site]
        for site in sites:
            process_wake(site, phys, turbines, args.overwrite)
        return

    if args.command == "floris-table":
        sites = ["kelmarsh", "penmanshiel"] if args.site == "all" else [args.site]
        for site in sites:
            out_dir = PHYSICAL / site
            target = out_dir / "wake_table_floris.parquet"
            if target.exists() and not args.overwrite:
                print(f"  [skip] {target.name}")
                continue
            curve = pd.read_parquet(out_dir / "power_curve.parquet")
            table = build_floris_table(site, phys, turbines, curve)
            table.to_parquet(target, index=False)
            loss = energy_weighted_loss(site, table)
            print(f"[{site}] FLORIS {len(table):,} grid points, "
                  f"energy-weighted wake loss = {loss:.1%} -> {target.name}")
        return

    if args.command == "p-phy":
        years: list[int] = []
        for part in args.years.split(","):
            if "-" in part:
                lo, hi = part.split("-")
                years.extend(range(int(lo), int(hi) + 1))
            else:
                years.append(int(part))
        sites = ["kelmarsh", "penmanshiel"] if args.site == "all" else [args.site]
        for site in sites:
            build_p_phy_all(site, sorted(years), args.overwrite)


if __name__ == "__main__":
    main()

"""Block 1 / Phase 2: three-layer cleaning masks and P_clean.

Reads the raw Greenbyte exports (yearly zips), builds a 10-minute long table per
site-year, applies the L1/L2/L3 masks defined in ``configs/cleaning_rules.yaml``
and writes ``data/cleaned/<site>/<site>_10min_<year>.parquet`` plus a mask
summary in ``data/cleaned/_summary.csv``.

Layers
------
L1 availability : inserted grid rows, NaN power/wind, Data Availability < 1
L2 physical     : negative/over-rated power, invalid wind speed, power at
                  near-zero wind, yaw mismatch, frozen power signal, icing
L3 consistency  : robust power-curve residual outlier, turbine-day
                  under-performance, curtailment

``p_clean_kw`` is the turbine power with hard-flagged samples set to NaN and
clipped to [0, rated]. Soft flags (yaw, icing, curve outlier, under-performance,
curtailment) are kept as columns so downstream users can choose.

Usage
-----
    python -m src.block1.cleaning --site kelmarsh --years 2016
    python -m src.block1.cleaning --site all --years 2016-2024
"""

from __future__ import annotations

import argparse
import re
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
CLEANED = ROOT / "data" / "cleaned"
CONFIG = ROOT / "configs"

# logical name -> exact column in the Greenbyte export (degree signs included)
RAW_COLUMNS = {
    "timestamp": "Date and time",
    "power_kw": "Power (kW)",
    "wind_speed_ms": "Wind speed (m/s)",
    "wind_dir_deg": "Wind direction (°)",
    "nacelle_deg": "Nacelle position (°)",
    "ws_dens_ms": "Density adjusted wind speed (m/s)",
    "ambient_temp_c": "Nacelle ambient temperature (°C)",
    "pitch_deg": "Blade angle (pitch position) A (°)",
    "availability": "Data Availability",
    "setpoint_kw": "Turbine Power setpoint (kW)",
    "curtail_loss_kwh": "Lost Production to Curtailment (Total) (kWh)",
    "wind_speed_std_ms": "Wind speed, Standard deviation (m/s)",
    "power_std_kw": "Power, Standard deviation (kW)",
}

FLAG_ORDER = [
    "l1_missing",
    "l1_nan",
    "l1_unavailable",
    "l1_gap",
    "l2_negative",
    "l2_over_rated",
    "l2_ws_invalid",
    "l2_power_ws_mismatch",
    "l2_yaw_mismatch",
    "l2_stuck",
    "l2_icing",
    "l3_curve_outlier",
    "l3_underperform_day",
    "l3_curtailment",
]


def load_config() -> tuple[dict, dict]:
    rules = yaml.safe_load((CONFIG / "cleaning_rules.yaml").read_text(encoding="utf-8"))
    params = yaml.safe_load((CONFIG / "turbine_params.yaml").read_text(encoding="utf-8"))
    return rules, params


def discover(site: str) -> dict[int, list[Path]]:
    by_year: dict[int, list[Path]] = {}
    for path in sorted((RAW / site).glob("*.zip")):
        match = re.search(r"SCADA_(20\d{2})", path.name)
        if match:
            by_year.setdefault(int(match.group(1)), []).append(path)
    return by_year


def resolve_columns(columns: list[str]) -> dict[str, str]:
    """Map logical names to raw columns, tolerating the leading '# ' and suffix drift."""
    normalised = {c: c.lstrip("# ").strip() for c in columns}
    resolved: dict[str, str] = {}
    for logical, want in RAW_COLUMNS.items():
        hit = next((c for c in columns if normalised[c] == want), None)
        if hit is None:
            stem = want.split(" (")[0]
            hit = next(
                (c for c in columns if normalised[c].split(" (")[0] == stem), None
            )
        if hit is not None:
            resolved[logical] = hit
    return resolved


def turbine_id(member: str) -> str:
    match = re.search(r"Turbine_Data_(Kelmarsh|Penmanshiel)_(\d+)_", member)
    if not match:
        return member
    site, number = match.group(1), int(match.group(2))
    return f"KWF{number}" if site == "Kelmarsh" else f"T{number:02d}"


def read_zip(zip_path: Path) -> pd.DataFrame:
    frames = []
    with zipfile.ZipFile(zip_path) as zf:
        members = [m for m in zf.namelist() if m.startswith("Turbine_Data_")]
        for member in members:
            with zf.open(member) as fh:
                header = pd.read_csv(fh, skiprows=9, nrows=0, encoding="utf-8")
            mapping = resolve_columns(list(header.columns))
            parts = []
            with zf.open(member) as fh:
                for chunk in pd.read_csv(
                    fh,
                    skiprows=9,
                    encoding="utf-8",
                    usecols=list(mapping.values()),
                    chunksize=400_000,
                    low_memory=False,
                ):
                    chunk = chunk.rename(columns={v: k for k, v in mapping.items()})
                    signal_cols = [c for c in chunk.columns if c != "timestamp"]
                    chunk = chunk.dropna(subset=signal_cols, how="all")
                    if len(chunk):
                        parts.append(chunk)
            df = pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()
            if df.empty:
                continue
            df["turbine_id"] = turbine_id(member)
            # 2023+ exports repeat each timestamp on many rows (one signal group per
            # row); keep the first non-null value per column and timestamp.
            df = df.groupby("timestamp", as_index=False, sort=True).first()
            frames.append(df)
    if not frames:
        raise ValueError(f"no Turbine_Data members in {zip_path}")
    return pd.concat(frames, ignore_index=True)


def load_site_year(site: str, year: int) -> pd.DataFrame:
    frames = [read_zip(p) for p in discover(site).get(year, [])]
    if not frames:
        raise FileNotFoundError(f"no raw zip for {site} {year}")
    df = pd.concat(frames, ignore_index=True)
    df = df.groupby(["turbine_id", "timestamp"], as_index=False, sort=True).first()
    df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")
    df = df.dropna(subset=["timestamp"])
    return df


def build_grid(df: pd.DataFrame, freq_minutes: int) -> pd.DataFrame:
    """Reindex every turbine onto its own 10-min grid between first and last row."""
    out = []
    freq = f"{freq_minutes}min"
    for tid, part in df.groupby("turbine_id", sort=True):
        part = part.sort_values("timestamp").drop_duplicates("timestamp", keep="last")
        full = pd.date_range(part["timestamp"].min(), part["timestamp"].max(), freq=freq)
        original = part.set_index("timestamp")
        part = original.reindex(full)
        part["l1_missing"] = ~part.index.isin(original.index)
        part["turbine_id"] = tid
        part.index.name = "timestamp"
        out.append(part.reset_index())
    return pd.concat(out, ignore_index=True)


def add_l1(df: pd.DataFrame, rules: dict) -> pd.DataFrame:
    cfg = rules["l1_availability"]
    df["l1_nan"] = df["power_kw"].isna() | df["wind_speed_ms"].isna()
    if "availability" in df:
        df["l1_unavailable"] = df["availability"].notna() & (
            df["availability"] < cfg["availability_min"]
        )
    else:
        df["l1_unavailable"] = False

    # long gaps: runs of missing grid rows longer than max_gap_minutes
    max_run = int(cfg["max_gap_minutes"] / rules["grid"]["freq_minutes"])
    df["l1_gap"] = False
    for tid, part in df.groupby("turbine_id", sort=False):
        mask = part["l1_missing"].to_numpy()
        if not mask.any():
            continue
        run_id = np.cumsum(~mask)
        runs = pd.Series(run_id).groupby(run_id).transform("size")
        df.loc[part.index, "l1_gap"] = mask & (runs.to_numpy() > max_run)
    return df


def add_l2(df: pd.DataFrame, rules: dict, rated_kw: float, cut_in: float) -> pd.DataFrame:
    cfg = rules["l2_physical"]
    power = df["power_kw"]
    ws = df["wind_speed_ms"]

    df["l2_negative"] = power < cfg["power_min_kw"]
    df["l2_over_rated"] = power > rated_kw * cfg["rated_tolerance"]
    df["l2_ws_invalid"] = (ws < cfg["ws_min_ms"]) | (ws > cfg["ws_max_ms"])
    df["l2_power_ws_mismatch"] = (ws < cfg["low_ws_threshold_ms"]) & (
        power > cfg["low_ws_power_kw"]
    )

    if "wind_dir_deg" in df and "nacelle_deg" in df:
        delta = (df["wind_dir_deg"] - df["nacelle_deg"] + 180) % 360 - 180
        df["l2_yaw_mismatch"] = (delta.abs() > cfg["yaw_mismatch_deg"]) & (
            power > cfg["yaw_min_power_kw"]
        )
    else:
        df["l2_yaw_mismatch"] = False

    window = int(cfg["stuck_window"])
    std_power = df.groupby("turbine_id")["power_kw"].transform(
        lambda s: s.rolling(window, min_periods=window).std()
    )
    std_ws = df.groupby("turbine_id")["wind_speed_ms"].transform(
        lambda s: s.rolling(window, min_periods=window).std()
    )
    df["l2_stuck"] = (std_power < 0.5) & (std_ws > cfg["stuck_ws_std_ms"])

    if "ambient_temp_c" in df:
        df["l2_icing"] = (
            (df["ambient_temp_c"] <= cfg["icing_temp_c"])
            & (ws >= max(cfg["icing_min_ws_ms"], cut_in))
            & (power < rated_kw * cfg["icing_power_frac"])
        )
    else:
        df["l2_icing"] = False
    return df


def fit_power_curve(df: pd.DataFrame, rules: dict, cut_in: float, cut_out: float):
    """Robust site power curve: median power per wind-speed bin, linearly filled."""
    cfg = rules["l3_consistency"]
    bin_ms = cfg["curve_bin_ms"]
    clean = df[
        (~df["l1_missing"]) & (~df["l1_nan"]) & (~df["l2_negative"])
        & (~df["l2_over_rated"]) & (~df["l2_ws_invalid"]) & (~df["l2_stuck"])
        & (df["wind_speed_ms"] >= cut_in) & (df["wind_speed_ms"] <= cut_out)
        & (df["power_kw"] >= 0)
    ]

    edges = np.arange(0, cut_out + bin_ms, bin_ms)
    centers = edges[:-1] + bin_ms / 2
    binned = pd.cut(clean["wind_speed_ms"], bins=edges, labels=centers, include_lowest=True)
    curve = clean.groupby(binned, observed=True)["power_kw"].agg(["median", "size"])
    curve = curve[curve["size"] >= cfg["curve_min_samples"]]
    if curve.empty:
        return None
    series = curve["median"].reindex(centers).interpolate(limit_direction="both")
    return series


def add_l3(df: pd.DataFrame, rules: dict, curve: pd.Series | None,
           rated_kw: float) -> pd.DataFrame:
    cfg = rules["l3_consistency"]
    df["l3_curve_outlier"] = False
    df["l3_underperform_day"] = False
    df["l3_curtailment"] = False

    if curve is not None:
        expected = pd.Series(
            np.interp(df["wind_speed_ms"], curve.index.to_numpy(), curve.to_numpy()),
            index=df.index,
        )
        resid = df["power_kw"] - expected
        base = df[
            (~df["l1_missing"]) & (~df["l1_nan"]) & (~df["l2_negative"])
            & (~df["l2_over_rated"]) & (~df["l2_stuck"]) & (df["power_kw"] >= 0)
        ]
        base_resid = base["power_kw"] - np.interp(
            base["wind_speed_ms"], curve.index.to_numpy(), curve.to_numpy()
        )
        # standardise the residual inside each wind-speed band so the plateau
        # (where residuals are naturally tight) is not over-flagged
        zbin = cfg["curve_z_bin_ms"]
        edges = np.arange(0, 30 + zbin, zbin)
        band = pd.cut(base["wind_speed_ms"], bins=edges, include_lowest=True)
        med = base_resid.groupby(band, observed=True).transform("median")
        mad = (base_resid - med).abs().groupby(band, observed=True).transform("median")
        scale = 1.4826 * mad.replace(0, np.nan)
        base_z = ((base_resid - med) / scale).abs()
        df.loc[base.index, "l3_curve_outlier"] = (base_z > cfg["curve_z_thresh"]).fillna(False)

        df["_resid"] = resid
        day = df["timestamp"].dt.floor("D")
        grp = df.groupby(["turbine_id", day])
        med_d = grp["_resid"].transform("median")
        cnt = grp["_resid"].transform("count")
        df["l3_underperform_day"] = (med_d < -cfg["underperform_kw"]) & (
            cnt >= cfg["underperform_min_samples"]
        )
        df = df.drop(columns="_resid")

        # curtailment: both the actual power and the controller setpoint sit well
        # below what the wind curve allows (the raw setpoint column alone is an
        # available-power signal, not a cut-off, so it cannot be used directly)
        if "setpoint_kw" in df:
            sp = df["setpoint_kw"]
            df["l3_curtailment"] = (
                (df["power_kw"] < cfg["curtail_power_frac"] * expected)
                & (sp < cfg["curtail_setpoint_frac"] * expected)
                & (expected > cfg["curtail_min_expected_kw"])
            )

    if "curtail_loss_kwh" in df:
        df["l3_curtailment"] = df["l3_curtailment"] | (df["curtail_loss_kwh"] > 0)
    return df


def finalise(df: pd.DataFrame, rules: dict, rated_kw: float) -> pd.DataFrame:
    hard = [f for f in rules["hard_flags"] if f in df]
    invalid = df[hard].any(axis=1)
    df["p_clean_kw"] = df["power_kw"].where(~invalid).clip(lower=0, upper=rated_kw)
    df["valid"] = ~invalid

    for flag in FLAG_ORDER:
        if flag not in df:
            df[flag] = False
        df[flag] = df[flag].fillna(False).astype("int8")

    cols = [
        "timestamp", "turbine_id", "power_kw", "p_clean_kw",
        "wind_speed_ms", "wind_dir_deg", "nacelle_deg", "ws_dens_ms",
        "ambient_temp_c", "availability", "setpoint_kw", "curtail_loss_kwh",
    ]
    cols = [c for c in cols if c in df]
    out = df[cols + FLAG_ORDER + ["valid"]].copy()
    out = out.rename(columns={"timestamp": "timestamp_utc"})
    return out.sort_values(["turbine_id", "timestamp_utc"]).reset_index(drop=True)


def summarise(out: pd.DataFrame, site: str, year: int) -> dict:
    row = {"site": site, "year": year, "rows": len(out),
           "turbines": out["turbine_id"].nunique(),
           "p_clean_coverage": round(float(out["valid"].mean()), 4)}
    for flag in FLAG_ORDER:
        row[f"{flag}_rate"] = round(float(out[flag].mean()), 4)
    return row


def process(site: str, year: int, rules: dict, params: dict, overwrite: bool) -> dict | None:
    target = CLEANED / site / f"{site}_10min_{year}.parquet"
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists() and not overwrite:
        print(f"  [skip] {target.name} exists")
        return None

    cfg = params[site]
    rated, cut_in, cut_out = cfg["rated_power"], cfg["v_cut_in"], cfg["v_cut_out"]

    print(f"[{site} {year}] reading raw zips ...", flush=True)
    raw = load_site_year(site, year)
    print(f"  rows={len(raw):,} turbines={raw['turbine_id'].nunique()}", flush=True)

    df = build_grid(raw, rules["grid"]["freq_minutes"])
    df = add_l1(df, rules)
    df = add_l2(df, rules, rated, cut_in)
    curve = fit_power_curve(df, rules, cut_in, cut_out)
    df = add_l3(df, rules, curve, rated)
    out = finalise(df, rules, rated)

    out.to_parquet(target, index=False, compression="snappy")
    row = summarise(out, site, year)
    print(f"  -> {target.name}: {row['rows']:,} rows, "
          f"p_clean coverage {row['p_clean_coverage']:.1%}", flush=True)
    return row


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--site", choices=["kelmarsh", "penmanshiel", "all"], default="all")
    parser.add_argument("--years", default="2016-2024")
    parser.add_argument("--overwrite", action="store_true")
    args = parser.parse_args(argv)

    rules, params = load_config()
    years = []
    for part in args.years.split(","):
        if "-" in part:
            lo, hi = part.split("-")
            years.extend(range(int(lo), int(hi) + 1))
        else:
            years.append(int(part))
    sites = ["kelmarsh", "penmanshiel"] if args.site == "all" else [args.site]

    rows = []
    for site in sites:
        for year in sorted(years):
            row = process(site, year, rules, params, args.overwrite)
            if row:
                rows.append(row)

    if rows:
        summary = pd.DataFrame(rows)
        path = CLEANED / "_summary.csv"
        if path.exists():
            old = pd.read_csv(path)
            summary = pd.concat([old, summary], ignore_index=True)
            summary = summary.drop_duplicates(["site", "year"], keep="last")
        summary.sort_values(["site", "year"]).to_csv(path, index=False)
        print(f"\nsummary -> {path}")


if __name__ == "__main__":
    main()

"""Physics-aware SCADA quality tools (R1, pure functions).

Implements the line-B core from docs/10: flag audit, fleet consensus,
window coverage and per-sample weights. No LLM, no I/O side effects.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
CLEANED = ROOT / "data" / "cleaned"


def load_clean(site: str, year: int = 2023) -> pd.DataFrame:
    d = pd.read_parquet(CLEANED / site / f"{site}_10min_{year}.parquet")
    d["timestamp_utc"] = pd.to_datetime(d["timestamp_utc"], utc=True)
    return d


def flag_rates(df: pd.DataFrame) -> dict:
    cols = [c for c in df.columns if c.startswith(("l1_", "l2_", "l3_"))]
    return {c: float(df[c].mean()) for c in cols}


def suspected_curtailment(df: pd.DataFrame, rated: float = 2050.0) -> pd.Series:
    """Power well below rated while setpoint is also capped: unlabelled curtailment."""
    sp = pd.to_numeric(df.get("setpoint_kw"), errors="coerce")
    p = pd.to_numeric(df["power_kw"], errors="coerce")
    cap = sp.notna() & (sp < 0.9 * rated)
    low = p.notna() & (p < 0.8 * rated)
    return (cap & low).fillna(False)


def fleet_deviation(df: pd.DataFrame, window: str = "6h", thresh: float = 0.12) -> pd.Series:
    """Per-turbine sustained deviation from the farm median (normalized power)."""
    d = df[["timestamp_utc", "turbine_id", "p_clean_kw"]].copy()
    d["p_norm"] = d.p_clean_kw / 2050.0
    piv = d.pivot_table(index="timestamp_utc", columns="turbine_id", values="p_norm")
    med = piv.median(axis=1)
    dev = piv.sub(med, axis=0).abs().rolling(window, min_periods=6).mean()
    out = dev.stack().rename("dev").reset_index()
    out.columns = ["timestamp_utc", "turbine_id", "fleet_dev"]
    return d.merge(out, on=["timestamp_utc", "turbine_id"], how="left")["fleet_dev"]


def quality_weights(df: pd.DataFrame, min_w: float = 0.1) -> pd.Series:
    """R1 weights from existing flags + fleet deviation."""
    w = pd.Series(1.0, index=df.index)
    for col, val in (("l3_curtailment", 0.2), ("l2_icing", 0.3),
                     ("l2_stuck", 0.5), ("l1_gap", 0.5),
                     ("l3_curve_outlier", 0.3)):
        if col in df.columns:
            w = w.where(~df[col].fillna(False).astype(bool), val)
    if {"timestamp_utc", "turbine_id", "p_clean_kw"}.issubset(df.columns):
        dev = fleet_deviation(df)
        w = w.where(~(dev > 0.15).fillna(False), np.minimum(w, 0.5))
    return w.clip(lower=min_w)


def window_coverage(df: pd.DataFrame, start, end, ws_step: float = 1.0) -> dict:
    d = df[(df.timestamp_utc >= start) & (df.timestamp_utc < end)].copy()
    d["ws_bin"] = pd.cut(d.wind_speed_ms, np.arange(0, 26 + ws_step, ws_step), right=False)
    d["wd_sector"] = (pd.to_numeric(d.wind_dir_deg, errors="coerce") // 30).astype("Int64")
    d["temp_bin"] = pd.cut(d.ambient_temp_c, [-30, -5, 0, 5, 10, 15, 20, 25, 40], right=False)
    return {
        "rows": int(len(d)),
        "ws_bins_nonzero": int(d.ws_bin.value_counts().gt(0).sum()),
        "ws_min_samples": int(d.ws_bin.value_counts().min()) if len(d) else 0,
        "wd_sectors": int(d.wd_sector.nunique()),
        "temp_bins": int(d.temp_bin.value_counts().gt(0).sum()),
        "n_turbines": int(d.turbine_id.nunique()),
        "ws_coverage": {str(k): float(v) for k, v in
                        d.ws_bin.value_counts(normalize=True).sort_index().items()},
    }


def site_report(site: str, start, end) -> dict:
    df = load_clean(site)
    return {
        "site": site,
        "flags": flag_rates(df),
        "suspected_curtailment_rate": float(suspected_curtailment(df).mean()),
        "coverage": window_coverage(df, start, end),
    }

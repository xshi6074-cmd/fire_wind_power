"""Physics-based unlabelled-curtailment probe.

Expected power comes from a robust SCADA power curve fitted on unflagged rows.
A row is a candidate when it is well below expected AND either (a) the setpoint
is below expected and power tracks that setpoint, or (b) power sits on a flat
plateau while wind is above cut-in. Icing/unavailable rows are excluded.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from . import tools

RATED = 2050.0


def power_curve(df: pd.DataFrame, bin_ms: float = 0.5) -> pd.DataFrame:
    bad = np.zeros(len(df), dtype=bool)
    for c in ("l3_curtailment", "l2_icing", "l2_stuck", "l1_gap", "l3_curve_outlier"):
        if c in df.columns:
            bad |= df[c].fillna(False).to_numpy(dtype=bool)
    d = df[(~bad) & df.p_clean_kw.notna() & df.wind_speed_ms.notna()].copy()
    d["bin"] = (d.wind_speed_ms / bin_ms).round() * bin_ms
    g = d.groupby("bin").agg(p=("p_clean_kw", "median"), n=("p_clean_kw", "size"))
    g = g[g.n >= 50]
    return g.reset_index()


def expected_power(df: pd.DataFrame, curve: pd.DataFrame) -> pd.Series:
    return pd.Series(np.interp(df.wind_speed_ms, curve.bin, curve.p), index=df.index)


def candidates(df: pd.DataFrame, curve: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=df.index)
    exp = expected_power(df, curve)
    out["expected_kw"] = exp
    out["deficit"] = df.p_clean_kw < 0.85 * exp
    sp = pd.to_numeric(df.get("setpoint_kw"), errors="coerce")
    out["cap"] = sp.notna() & (sp < 0.95 * exp)
    out["near_setpoint"] = (df.p_clean_kw - sp).abs() < 0.10 * exp
    plateau = (
        df.sort_values(["turbine_id", "timestamp_utc"])
        .groupby("turbine_id")["p_clean_kw"]
        .transform(lambda s: s.rolling(6, min_periods=6).std())
    )
    out["plateau"] = (plateau < 0.02 * RATED) & (df.wind_speed_ms > 4.0)
    out["candidate"] = (
        out.deficit & ((out.cap & out.near_setpoint) | out.plateau)
        & ~df.get("l2_icing", pd.Series(False, index=df.index)).fillna(False)
        & ~df.get("l1_unavailable", pd.Series(False, index=df.index)).fillna(False)
        & df.p_clean_kw.notna()
    )
    return out


def probe(site: str, start=None, end=None) -> dict:
    df = tools.load_clean(site)
    if start is not None:
        df = df[(df.timestamp_utc >= start) & (df.timestamp_utc < end)]
    curve = power_curve(df)
    c = candidates(df, curve)
    flagged = df.get("l3_curtailment", pd.Series(False, index=df.index)).fillna(False)
    cand = c.candidate.fillna(False)
    tp = int((cand & flagged).sum())
    return {
        "site": site,
        "rows": int(len(df)),
        "candidate_rate": float(cand.mean()),
        "candidates": int(cand.sum()),
        "flagged_rate": float(flagged.mean()),
        "flagged": int(flagged.sum()),
        "recall_on_flagged": float(tp / flagged.sum()) if flagged.sum() else None,
        "candidate_precision_proxy": float(tp / cand.sum()) if cand.sum() else None,
        "new_unflagged_candidates": int((cand & ~flagged).sum()),
    }

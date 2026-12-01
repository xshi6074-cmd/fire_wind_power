"""Data-cleaning arm: causal port of the teammate's Greenbyte hard rules
(2026-12-01). Source: xshi6074-cmd/fire_wind_power branch
task/cold_start/align-20261128, pipeline/source_transfer/code/src/block1/cleaning.py
+ configs/cleaning_rules.yaml (fetched 2026-12-01; commit recorded in
leakage-check.json).

Ported (causal, computable from our SCADA wind/power/time arrays):
- l1_missing / l1_nan: from the existing validity mask;
- l1_gap_causal: a missing run is flagged only once its length UP TO time t
  exceeds max_gap (the teammate's l1_gap uses the FULL run length - future
  information - and is NOT ported as-is);
- l2_negative (power < -30 kW), l2_over_rated (> 1.05 x rated),
  l2_ws_invalid (ws < 0 or > 40), l2_power_ws_mismatch (ws < 1.5 and
  power > 50 kW): point-wise, causal;
- l2_stuck: trailing rolling window (6 x 10min, min_periods=window, NO
  centering, no bfill/two-sided interpolation): power constant while wind
  std > 1 m/s - causal by construction.

NOT ported into training filters (future information, kept diagnostic-only
per directive): l3_curve_outlier (whole-frame curve fit), l3_underperform_day
(daily groupby), l3_curtailment. NOT portable from our arrays (recorded):
icing (needs temperature), yaw mismatch (needs nacelle yaw), availability
flag (needs Greenbyte availability column).

Wind-valid vs power-invalid are SEPARATE masks: a power fault never deletes
a valid wind label; a wind fault masks wind labels (and the power mapping
fit uses power_ok & wind_ok).
"""
import numpy as np
import pandas as pd

RATED_KW = 2050.0
RULES = {  # from teammate cleaning_rules.yaml (values unchanged)
    "max_gap_points": 3,          # 30 min at 10-min grid
    "power_min_kw": -30.0,
    "rated_tolerance": 1.05,
    "ws_min_ms": 0.0,
    "ws_max_ms": 40.0,
    "low_ws_power_kw": 50.0,
    "low_ws_threshold_ms": 1.5,
    "stuck_window": 6,
    "stuck_ws_std_ms": 1.0,
}


def cleaning_masks(wind, power, valid, rules=RULES):
    """wind/power: (n,) float arrays on the 10-min grid (NaN where missing);
    valid: (n,) bool base validity. Returns dict of boolean masks
    (True = bad) plus wind_ok / power_ok. All rules causal."""
    wind = np.asarray(wind, dtype=np.float64)
    power = np.asarray(power, dtype=np.float64)
    valid = np.asarray(valid, dtype=bool)
    n = len(wind)
    out = {}
    missing = ~valid | ~np.isfinite(wind) & ~np.isfinite(power)
    out["l1_missing"] = missing
    # causal gap: length of the missing run UP TO t
    gap = np.zeros(n, dtype=np.int64)
    run = 0
    for i in range(n):
        run = run + 1 if missing[i] else 0
        gap[i] = run
    out["l1_gap_causal"] = missing & (gap > rules["max_gap_points"])
    ws_bad = np.isfinite(wind) & ((wind < rules["ws_min_ms"])
                                  | (wind > rules["ws_max_ms"]))
    out["l2_ws_invalid"] = ws_bad
    p_neg = np.isfinite(power) & (power < rules["power_min_kw"])
    p_over = np.isfinite(power) & (power > rules["rated_tolerance"] * RATED_KW)
    out["l2_negative"] = p_neg
    out["l2_over_rated"] = p_over
    out["l2_power_ws_mismatch"] = (np.isfinite(wind) & np.isfinite(power)
                                   & (wind < rules["low_ws_threshold_ms"])
                                   & (power > rules["low_ws_power_kw"]))
    # stuck power: trailing window, constant power, windy
    w = rules["stuck_window"]
    ps = pd.Series(power)
    ws = pd.Series(wind)
    p_max = ps.rolling(w, min_periods=w).max()  # trailing, no center
    p_min = ps.rolling(w, min_periods=w).min()
    ws_std = ws.rolling(w, min_periods=w).std()
    out["l2_stuck"] = ((p_max - p_min == 0)
                       & (ws_std > rules["stuck_ws_std_ms"])).fillna(False).to_numpy()
    power_bad = (out["l1_missing"] | out["l2_negative"] | out["l2_over_rated"]
                 | out["l2_power_ws_mismatch"] | out["l2_stuck"])
    wind_bad = out["l1_missing"] | out["l2_ws_invalid"]
    out["power_ok"] = ~power_bad
    out["wind_ok"] = ~wind_bad
    return out


import os
from pathlib import Path as _Path


def _load_repo_cleaning():
    """Import the repo's real cleaning module
    (pipeline/source_transfer/code/src/block1/cleaning.py, main @ eb39457:
    read_zip L116, load_site_year L152, add_l1 L179, add_l2 L202,
    finalise L321) plus its configs/cleaning_rules.yaml."""
    import importlib.util
    import yaml
    roots = []
    if os.environ.get("KP_COLDSTART_REPO"):
        roots.append(_Path(os.environ["KP_COLDSTART_REPO"]))
    roots.append(_Path(__file__).resolve().parents[4])  # repo checkout
    for root in roots:
        mod_p = root / "pipeline/source_transfer/code/src/block1/cleaning.py"
        cfg_p = root / "pipeline/source_transfer/code/configs/cleaning_rules.yaml"
        if mod_p.exists() and cfg_p.exists():
            spec = importlib.util.spec_from_file_location(
                "teammate_cleaning", mod_p)
            mod = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(mod)
            rules = yaml.safe_load(cfg_p.read_text(encoding="utf-8"))
            return mod, rules, str(mod_p)
    raise FileNotFoundError(
        "teammate cleaning requested but pipeline/source_transfer/code/src/block1/"
        "cleaning.py + configs/cleaning_rules.yaml not found; set "
        "KP_COLDSTART_REPO to the repo checkout - teammate cells are "
        "BLOCKED until the real rules are importable")


def teammate_masks(ns, wind, power, had_raw_row, available=None,
                   turbine_id="T"):
    """Masks from the REPO's hard rules (add_l1/add_l2) with ONE documented
    causal adaptation: l1_gap uses the run length UP TO t instead of the
    full-run length (their version reads future rows). Everything else -
    thresholds, rule set, hard_flags - is theirs, unmodified. L3 flags are
    NOT computed here (diagnostic-only per protocol)."""
    mod, rules, src = _load_repo_cleaning()
    n = len(ns)
    df = pd.DataFrame({
        "turbine_id": turbine_id,
        "timestamp": pd.to_datetime(ns),
        "wind_speed_ms": np.asarray(wind, dtype=np.float64),
        "power_kw": np.asarray(power, dtype=np.float64),
        "l1_missing": ~np.asarray(had_raw_row, dtype=bool)})
    if available is not None:
        df["availability"] = np.asarray(available, dtype=np.float64)
    df = mod.add_l1(df, rules)
    df = mod.add_l2(df, rules, RATED_KW, cut_in=3.0)
    # causal l1_gap override (documented adaptation)
    gap = np.zeros(n, dtype=np.int64)
    run = 0
    miss = df["l1_missing"].to_numpy()
    for i in range(n):
        run = run + 1 if miss[i] else 0
        gap[i] = run
    max_run = int(rules["l1_availability"]["max_gap_minutes"]
                  / rules["grid"]["freq_minutes"])
    df["l1_gap"] = miss & (gap > max_run)
    hard = [f for f in rules["hard_flags"] if f in df.columns]
    power_bad = df[hard].any(axis=1).to_numpy()
    # repo finalise semantics (L321): p_clean = power.where(~hard)
    # .clip(0, rated) - soft values (-20 kW, 1.02x rated) are CLIPPED, not
    # dropped; teammate training targets / map fits use this column
    power_target = df["power_kw"].where(~power_bad).clip(
        lower=0.0, upper=RATED_KW).to_numpy()
    wind_bad = (df["l1_missing"] | df["l2_ws_invalid"]
                | df.get("l1_unavailable", False)).to_numpy()         if hasattr(df.get("l1_unavailable", False), "to_numpy") else         (df["l1_missing"] | df["l2_ws_invalid"]).to_numpy()
    return {"power_ok": ~power_bad, "wind_ok": ~wind_bad,
            "power_target": power_target,
            "_ns": np.asarray(ns),
            "_meta": {"source": src, "hard_flags": hard,
                      "power_target": "repo finalise: hard-mask + clip[0,"
                                      "rated] (soft values clipped)",
                      "l1_gap": "causal adaptation of the repo full-run "
                                "rule (documented)",
                      "l3": "not computed (diagnostic-only)"}}


def masks_for(cleaning, ns, wind, power, had_raw_row, available=None,
              turbine_id="T"):
    """Unified cleaning dispatcher: original | teammate | causal."""
    if cleaning in (None, "original"):
        ok = np.asarray(had_raw_row, dtype=bool) &             np.isfinite(wind) & np.isfinite(power)
        return {"power_ok": ok.copy(), "wind_ok": ok.copy(),
                "_ns": np.asarray(ns), "_meta": {"source": "base validity "
                "(had_raw_row & finite originals); no added cleaning"}}
    if cleaning == "teammate":
        return teammate_masks(ns, wind, power, had_raw_row, available,
                              turbine_id)
    if cleaning in ("causal", "clean"):
        m = cleaning_masks(wind, power,
                           np.asarray(had_raw_row, dtype=bool)
                           if available is None else
                           np.asarray(had_raw_row, bool)
                           & np.asarray(available, bool))
        m["_ns"] = np.asarray(ns)
        return m
    raise ValueError(f"unknown cleaning setting: {cleaning}")

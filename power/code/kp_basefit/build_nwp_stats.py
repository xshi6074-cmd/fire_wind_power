"""Build 10-minute interpolated GEFS ensemble statistics per init day and farm.

Per ensemble member: linearly interpolate u/v (and temperature/pressure) from the
native 3h lead grid onto the 10-minute grid, then wind speed per member, then
ensemble mean/std. No observations are used, so there is no future leakage; the
assumed availability is init_time + 7h (user-confirmed 2026-11-26).
"""
from __future__ import annotations

import json
import time

import numpy as np
import pandas as pd

from .common import FARMS, data_root, load_config, md5_of, stage_dir

GRID_SECONDS = np.arange(0, 72 * 3600 + 1, 600, dtype=np.float64)
EXPECTED_MEMBERS = 31


def stats_for_file(path) -> tuple[pd.DataFrame, dict]:
    raw = pd.read_parquet(path)
    init_time = raw.init_time.iloc[0]
    grid_t = init_time + pd.to_timedelta(GRID_SECONDS, unit="s")
    members = sorted(raw.ensemble_member.unique())
    cols = {"u": [], "v": [], "t": [], "p": []}
    present = []
    for member in members:
        part = raw[raw.ensemble_member == member].sort_values("lead_time")
        if len(part) < 2:
            continue
        x = part.lead_time.dt.total_seconds().to_numpy(dtype=np.float64)
        if x[0] > 0.0 or x[-1] < GRID_SECONDS[-1]:
            # member does not span the full grid; interpolation edges stay NaN
            pass
        cols["u"].append(np.interp(GRID_SECONDS, x, part.wind_u_80m, left=np.nan, right=np.nan))
        cols["v"].append(np.interp(GRID_SECONDS, x, part.wind_v_80m, left=np.nan, right=np.nan))
        cols["t"].append(np.interp(GRID_SECONDS, x, part.temperature_80m, left=np.nan, right=np.nan))
        cols["p"].append(np.interp(GRID_SECONDS, x, part.pressure_80m, left=np.nan, right=np.nan))
        present.append(int(member))
    u = np.vstack(cols["u"])
    v = np.vstack(cols["v"])
    temp = np.vstack(cols["t"])
    pres = np.vstack(cols["p"])
    speed = np.hypot(u, v)
    with np.errstate(invalid="ignore"):
        out = pd.DataFrame({
            "init_time": init_time,
            "valid_time": grid_t,
            "nwp_ws_mean": np.nanmean(speed, axis=0),
            "nwp_ws_std": np.nanstd(speed, axis=0),
            "nwp_u_mean": np.nanmean(u, axis=0),
            "nwp_v_mean": np.nanmean(v, axis=0),
            "nwp_temp_c": np.nanmean(temp, axis=0),
            "nwp_pres_pa": np.nanmean(pres, axis=0),
            "n_members": np.sum(~np.isnan(speed), axis=0).astype(np.int16),
        })
    out["lead_hours"] = (out.valid_time - out.init_time).dt.total_seconds() / 3600.0
    qa = {
        "file": path.name, "md5": md5_of(path), "init_time": str(init_time),
        "members_present": len(present), "members_missing": sorted(set(range(EXPECTED_MEMBERS)) - set(present)),
        "rows_raw": int(len(raw)), "rows_grid": int(len(out)),
        "grid_nan_rows": int(out.nwp_ws_mean.isna().sum()),
        "min_members_per_step": int(out.n_members.min()), "max_members_per_step": int(out.n_members.max()),
    }
    return out, qa


def build_farm(cfg: dict, farm: str, only_dates: set[str] | None = None) -> dict:
    src = data_root(cfg) / "gefs" / farm
    files = sorted(src.glob("*.parquet"))
    if only_dates is not None:
        files = [f for f in files if f.stem in only_dates]
    frames, qa = [], []
    for path in files:
        frame, rec = stats_for_file(path)
        frames.append(frame)
        qa.append(rec)
    stats = pd.concat(frames, ignore_index=True)
    out_path = stage_dir(cfg, "nwp_stats") / f"{farm}.parquet"
    stats.to_parquet(out_path, index=False)
    summary = {
        "farm": farm, "files": len(files), "rows": int(len(stats)),
        "out": str(out_path), "out_md5": md5_of(out_path),
        "members_missing_any": sorted({m for rec in qa for m in rec["members_missing"]}),
        "grid_nan_rows_total": int(stats.nwp_ws_mean.isna().sum()),
        "temp_c_range": [float(stats.nwp_temp_c.min()), float(stats.nwp_temp_c.max())],
        "pres_pa_range": [float(stats.nwp_pres_pa.min()), float(stats.nwp_pres_pa.max())],
        "ws_mean_range": [float(stats.nwp_ws_mean.min()), float(stats.nwp_ws_mean.max())],
        "per_file": qa,
    }
    return summary


def build_hist_series(cfg: dict, farm: str) -> dict:
    """For each 10-min timestamp s, the latest GEFS init with init+7h <= s.

    Used for historical residual construction: the recorded lead is the one that
    was actually visible at s; no cycle published after s is used.
    """
    stats = pd.read_parquet(stage_dir(cfg, "nwp_stats") / f"{farm}.parquet")
    by_init = {init: grp.set_index("valid_time")
               for init, grp in stats.groupby("init_time")}
    inits = np.array(sorted(by_init))
    lag = pd.Timedelta(hours=cfg["gefs_availability_lag_hours"])
    lo, hi = (pd.Timestamp(v, tz="UTC") for v in cfg["hist_series"])
    stamps = pd.date_range(lo, hi, freq=f"{cfg['step_minutes']}min", inclusive="left", tz="UTC")
    # latest daily init with init + lag <= s  == floor((s - lag) to day)
    chosen = (stamps - lag).floor("D")
    rows = []
    missing = 0
    for stamp, init in zip(stamps, chosen):
        table = by_init.get(init)
        rec = None if table is None else table["nwp_ws_mean"].get(stamp)
        if rec is None or (isinstance(rec, float) and np.isnan(rec)):
            missing += 1
            rec = np.nan
        rows.append((stamp, init, (stamp - init).total_seconds() / 3600.0, rec))
    hist = pd.DataFrame(rows, columns=["timestamp", "nwp_init_time", "nwp_lead_hours", "b_w_ms"])
    hist["nwp_available_time"] = hist.nwp_init_time + lag
    out_path = stage_dir(cfg, "nwp_stats") / f"{farm}_hist.parquet"
    hist.to_parquet(out_path, index=False)
    return {"farm": farm, "rows": int(len(hist)), "missing_points": missing,
            "out": str(out_path), "out_md5": md5_of(out_path),
            "lead_hours_range": [float(hist.nwp_lead_hours.min()), float(hist.nwp_lead_hours.max())]}


def main(config_path: str | None = None, only_dates: set[str] | None = None) -> dict:
    cfg = load_config(config_path)
    started = time.time()
    result = {"farms": {}, "hist": {}, "wall_seconds": None}
    for farm in FARMS:
        result["farms"][farm] = build_farm(cfg, farm, only_dates=only_dates)
    for farm in FARMS:
        result["hist"][farm] = build_hist_series(cfg, farm)
    result["wall_seconds"] = round(time.time() - started, 2)
    # hist series spot-check against issue_runs rule at hourly stamps
    for farm in FARMS:
        issues = load_issues_check(cfg, farm)
        result["hist"][farm]["issue_rule_consistency"] = issues
    manifest = stage_dir(cfg, "nwp_stats") / "manifest.json"
    # per_file QA is bulky; keep ranges only in the compact manifest copy
    compact = json.loads(json.dumps(result, default=str))
    for farm in FARMS:
        compact["farms"][farm]["per_file"] = f"{len(result['farms'][farm]['per_file'])} records in nwp_stats/{farm}_qa.json"
        with open(stage_dir(cfg, "nwp_stats") / f"{farm}_qa.json", "w", encoding="utf-8") as fh:
            json.dump(result["farms"][farm]["per_file"], fh, indent=1, default=str)
    with open(manifest, "w", encoding="utf-8") as fh:
        json.dump(compact, fh, indent=1, default=str)
    return result


def load_issues_check(cfg: dict, farm: str) -> dict:
    """Verify hist init-selection rule reproduces issue_runs at hourly origins."""
    from .common import load_issues
    issues = load_issues(cfg, farm)
    lag = pd.Timedelta(hours=cfg["gefs_availability_lag_hours"])
    expected = (issues.issue_time - lag).dt.floor("D")
    agree = int((expected == issues.init_time).sum())
    return {"origins": int(len(issues)), "agree": agree, "disagree": int(len(issues) - agree)}


if __name__ == "__main__":
    import sys
    main(sys.argv[1] if len(sys.argv) > 1 else None)

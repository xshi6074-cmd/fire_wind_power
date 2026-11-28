"""Assemble per-(origin, valid_time) NWP feature tables for each farm.

For every hourly origin, the init selected by the frozen issue_runs table
(7h availability assumption) provides the 144 forecast steps (origin, origin+24h].
Every row carries its partition from the full-window attribution rule; origins
whose 24h label window crosses a partition boundary are dropped (kept in a
dropped_origins list for the evidence file).
"""
from __future__ import annotations

import json
import time

import numpy as np
import pandas as pd

from .common import (FARMS, load_config, load_issues, md5_of, origin_grid,
                     stage_dir, window_partition)

NWP_COLS = ["nwp_ws_mean", "nwp_ws_std", "nwp_u_mean", "nwp_v_mean",
            "nwp_temp_c", "nwp_pres_pa", "n_members"]


def build_farm_features(cfg: dict, farm: str,
                        origins: pd.DatetimeIndex | None = None) -> dict:
    stats = pd.read_parquet(stage_dir(cfg, "nwp_stats") / f"{farm}.parquet")
    by_init = {init: grp.set_index("valid_time")[NWP_COLS]
               for init, grp in stats.groupby("init_time")}
    issues = load_issues(cfg, farm).set_index("issue_time")
    if origins is None:
        origins = origin_grid(cfg)
    limit = cfg.get("debug_origins_per_partition")
    if limit:
        counts: dict[str, int] = {}
        kept = []
        for origin in origins:
            part = window_partition(cfg, origin) or "dropped"
            if counts.get(part, 0) < limit:
                counts[part] = counts.get(part, 0) + 1
                kept.append(origin)
        origins = pd.DatetimeIndex(kept)
    horizon = pd.Timedelta(hours=cfg["horizon_hours"])
    step = pd.Timedelta(minutes=cfg["step_minutes"])
    frames, dropped, short = [], [], []
    for origin in origins:
        part = window_partition(cfg, origin)
        if part is None:
            dropped.append(str(origin))
            continue
        issue = issues.loc[origin]
        table = by_init.get(issue.init_time)
        if table is None:
            short.append({"origin": str(origin), "reason": "init missing from stats"})
            continue
        window = table.loc[(table.index > origin) & (table.index <= origin + horizon)]
        if len(window) != cfg["horizon_hours"] * 60 // cfg["step_minutes"]:
            short.append({"origin": str(origin), "reason": f"{len(window)} steps"})
            continue
        frame = window.reset_index()
        frame.insert(0, "origin", origin)
        frame["init_time"] = issue.init_time
        frame["nwp_available_time"] = issue.available_time_assumed
        frame["forecast_age_hours"] = issue.forecast_age.total_seconds() / 3600.0
        frame["lead_hours"] = (frame.valid_time - origin).dt.total_seconds() / 3600.0
        frame["partition"] = part
        frames.append(frame)
    feat = pd.concat(frames, ignore_index=True)
    assert (feat.nwp_available_time <= feat.origin).all(), "NWP availability violated"
    assert ((feat.lead_hours > 0) & (feat.lead_hours <= cfg["horizon_hours"])).all()
    out_path = stage_dir(cfg, "features") / f"{farm}.parquet"
    feat.to_parquet(out_path, index=False)
    return {
        "farm": farm, "rows": int(len(feat)),
        "origins_kept": int(feat.origin.nunique()),
        "origins_dropped_cross_boundary": dropped,
        "origins_incomplete": short,
        "feature_nan_rows": int(feat[NWP_COLS[:6]].isna().any(axis=1).sum()),
        "partition_rows": feat.partition.value_counts().to_dict(),
        "lead_hours_range": [float(feat.lead_hours.min()), float(feat.lead_hours.max())],
        "out": str(out_path), "out_md5": md5_of(out_path),
    }


def main(config_path: str | None = None,
         origins: dict[str, pd.DatetimeIndex] | None = None) -> dict:
    cfg = load_config(config_path)
    started = time.time()
    result = {"wall_seconds": None}
    for farm in FARMS:
        result[farm] = build_farm_features(cfg, farm, None if origins is None else origins.get(farm))
    result["wall_seconds"] = round(time.time() - started, 2)
    with open(stage_dir(cfg, "features") / "manifest.json", "w", encoding="utf-8") as fh:
        json.dump(result, fh, indent=1, default=str)
    return result


if __name__ == "__main__":
    import sys
    main(sys.argv[1] if len(sys.argv) > 1 else None)

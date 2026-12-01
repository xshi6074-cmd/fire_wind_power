"""Build the FLORIS-based P_phy variant (experiment, not the default chain).

Mirrors ``physical.build_p_phy_all`` but reads ``wake_table_floris.parquet``
and writes ``<site>_p_phy_<year>_floris.parquet`` plus ``_summary_floris.csv``.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.block1.physical import (
    CLEANED,
    PHYSICAL,
    _farm_obs,
    build_floris_table,
    build_p_phy,
    calibrate,
    load_config,
    load_weather,
    p_phy_summary,
)


def table_for(site: str, year: int, phys: dict, turbines: dict, curve: pd.DataFrame) -> pd.DataFrame:
    out_dir = PHYSICAL / site
    full = pd.read_parquet(out_dir / "wake_table_floris.parquet")
    cleaned = pd.read_parquet(
        CLEANED / site / f"{site}_10min_{year}.parquet", columns=["turbine_id"]
    )
    ids = sorted(cleaned["turbine_id"].unique().tolist())
    full_ids = sorted(r["id"] for r in turbines[site]["layout"])
    if ids == full_ids:
        return full
    tag = f"{len(ids)}wt"
    path = out_dir / f"wake_table_floris_{tag}.parquet"
    if not path.exists():
        sub = build_floris_table(site, phys, turbines, curve, ids=ids)
        sub.to_parquet(path, index=False)
    return pd.read_parquet(path)


def main() -> None:
    phys, turbines = load_config()
    years = list(range(2016, 2025))
    rows = []
    for site in ["kelmarsh", "penmanshiel"]:
        out_dir = PHYSICAL / site
        curve = pd.read_parquet(out_dir / "power_curve.parquet")
        table = pd.read_parquet(out_dir / "wake_table_floris.parquet")
        weather = load_weather(site)
        calib = calibrate(site, weather, table)
        calib["hub_height"] = turbines[site]["hub_height"]

        probe = build_p_phy(site, 2019, calib, table_for(site, 2019, phys, turbines, curve))
        obs = _farm_obs(site, 2019)
        j = probe.set_index("timestamp_utc").join(obs, how="inner").dropna()
        calib["bias_factor"] = round(float(np.clip(j["p_obs_kw"].mean() / j["p_phy_wake_kw"].mean(), 0.8, 1.3)), 4)
        print(f"[{site}] floris calibration factor {calib['bias_factor']}")

        for year in years:
            t = table_for(site, year, phys, turbines, curve)
            pphy = build_p_phy(site, year, calib, t)
            pphy.to_parquet(out_dir / f"{site}_p_phy_{year}_floris.parquet", index=False)
            rows.append(p_phy_summary(site, year, pphy))

    summary = pd.DataFrame(rows).sort_values(["site", "year"])
    summary.to_csv(PHYSICAL / "_summary_floris.csv", index=False)
    print(summary[["site", "year", "n_turbines", "obs_mean_kw", "phy_wake_mean_kw", "bias_kw"]].to_string(index=False))


if __name__ == "__main__":
    main()

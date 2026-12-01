"""Cold-start P_phy with the wake table, GEFS speed + ERA5 direction.

GEFS u/v archive reads are too slow for a full year in this environment, so the
wake table uses GEFS `v_eq` for wind speed and ERA5 100 m direction as a proxy
for direction (direction errors matter less than speed for wake losses).
Outputs `data/physical_coldstart_gefs_wake/<window>/<site>/p_phy_2023.parquet`.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from src.block1 import physical as ph  # noqa: E402
from coldstart_gefs import CLEANED, COLD, gefs_by_farm, hub_weather, windows  # noqa: E402

RAW = ROOT / "data" / "raw" / "era5"
OUT = ROOT / "data" / "physical_coldstart_gefs_wake"


def era5_wd(site: str) -> pd.Series:
    w = pd.read_parquet(RAW / f"openmeteo_{site}_2016_2024.parquet")
    w = w[(w.timestamp_utc >= "2023-01-01") & (w.timestamp_utc < "2024-01-01")]
    h = w.set_index("timestamp_utc").sort_index()
    grid = pd.date_range("2023-01-01", "2023-12-31 23:50", freq="10min")
    rad = np.deg2rad(h["wd100_deg"].astype(float))
    s = np.interp(grid.astype("int64"), h.index.astype("int64"), rad.map(np.sin).to_numpy())
    c = np.interp(grid.astype("int64"), h.index.astype("int64"), rad.map(np.cos).to_numpy())
    return pd.Series((np.degrees(np.arctan2(s, c)) + 360.0) % 360.0, index=grid, name="wd_era5")


def build(site: str, hub: float, curve: pd.DataFrame, factor: float,
          wd: pd.Series, weather: pd.DataFrame) -> pd.DataFrame:
    phys, turbines = ph.load_config()
    table = ph.build_wake_table(site, phys, turbines, curve)
    _, f_wake, f_nw = ph.table_interpolators(table)
    v_eq = weather["v_eq"].reindex(wd.index)
    ok = v_eq.notna() & wd.notna()
    pts = np.column_stack([wd[ok].to_numpy(), np.clip(v_eq[ok].to_numpy(), 0, 25)])
    out = pd.DataFrame(index=wd.index)
    out["p_phy_wake_kw"] = np.where(ok, f_wake(pts) * factor, np.nan)
    out["p_phy_nw_kw"] = np.where(ok, f_nw(pts) * factor, np.nan)
    out["v_eq_ms"] = v_eq
    out["wd_proxy_deg"] = wd
    return out.dropna(subset=["p_phy_wake_kw"])


def farm_obs(site: str) -> pd.Series:
    d = pd.read_parquet(CLEANED / site / f"{site}_10min_2023.parquet")
    v = d[d.valid]
    return v.groupby("timestamp_utc").p_clean_kw.sum(min_count=1).rename("p_obs_kw")


def main() -> None:
    weather = gefs_by_farm()
    src_curve = pd.read_parquet(COLD / "kelmarsh" / "power_curve.parquet")
    src = build("kelmarsh", 78.5, src_curve, 1.0, era5_wd("kelmarsh"),
                hub_weather(weather["Kelmarsh"], 78.5))
    out = OUT / "kelmarsh"
    out.mkdir(parents=True, exist_ok=True)
    src.to_parquet(out / "p_phy_2023.parquet")

    tgt_w = hub_weather(weather["Penmanshiel"], 59.0)
    wd = era5_wd("penmanshiel")
    for w in windows():
        curve = pd.read_parquet(COLD / w["id"] / "penmanshiel" / "power_curve.parquet")
        raw = build("penmanshiel", 59.0, curve, 1.0, wd, tgt_w)
        vis = raw[(raw.index >= w["visible_start"]) & (raw.index < w["visible_end"])].join(
            farm_obs("penmanshiel"), how="inner")
        factor = float(np.clip(vis.p_obs_kw.sum() / vis.p_phy_wake_kw.sum(), 0.8, 1.3))
        raw = build("penmanshiel", 59.0, curve, factor, wd, tgt_w)
        d = OUT / w["id"] / "penmanshiel"
        d.mkdir(parents=True, exist_ok=True)
        raw.to_parquet(d / "p_phy_2023.parquet")
        (d / "calibration.json").write_text(json.dumps(
            {"window": w["id"], "factor": factor, "speed": "gefs_v_eq",
             "direction": "era5_wd_proxy"}, indent=2), encoding="utf-8")
        print(f"[{w['id']}] factor {factor:.3f}")


if __name__ == "__main__":
    main()

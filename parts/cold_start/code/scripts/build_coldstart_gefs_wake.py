"""Cold-start P_phy with the wake table, driven by GEFS u/v direction.

Uses the monthly-batched `gefs_2023_uv` cache (3-hourly leads, 31 members).
Direction is the ensemble-mean vector; speed comes from the existing
`speed/temp/pres` cache. Outputs
`data/physical_coldstart_gefs_wake/<window>/<site>/p_phy_2023.parquet`.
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

UV = ROOT / "data" / "raw" / "gefs_2023_uv"
OUT = ROOT / "data" / "physical_coldstart_gefs_wake"
GRID_H = np.arange(0, 72 + 1e-6, 1 / 6)
LEAD_H = np.arange(0, 73, 3)
FARMS = ("Kelmarsh", "Penmanshiel")


def uv_series() -> dict[str, pd.DataFrame]:
    grid = pd.date_range("2023-01-01", "2023-12-31 23:50", freq="10min")
    data = {f: pd.DataFrame(index=grid, columns=["u", "v"], dtype=float) for f in FARMS}
    for day in pd.date_range("2022-12-31", "2023-12-31", freq="D"):
        path = UV / f"{day:%Y-%m-%d}.npz"
        if not path.exists():
            continue
        z = np.load(path)
        start, end = day + pd.Timedelta(hours=7), day + pd.Timedelta(days=1, hours=7)
        stamp = grid[(grid >= start) & (grid < end)]
        idx = ((stamp - day) / pd.Timedelta(minutes=10)).astype(int)
        ok = idx < len(GRID_H)
        stamp, idx = stamp[ok], idx[ok]
        for farm in FARMS:
            u = z[f"{farm}|u_mean"].mean(axis=0)
            v = z[f"{farm}|v_mean"].mean(axis=0)
            data[farm].loc[stamp, "u"] = np.interp(GRID_H[idx], LEAD_H, u)
            data[farm].loc[stamp, "v"] = np.interp(GRID_H[idx], LEAD_H, v)
    return data


def build(site: str, hub: float, curve: pd.DataFrame, factor: float,
          uv: pd.DataFrame, weather: pd.DataFrame) -> pd.DataFrame:
    phys, turbines = ph.load_config()
    table = ph.build_wake_table(site, phys, turbines, curve)
    _, f_wake, f_nw = ph.table_interpolators(table)
    v_eq = weather["v_eq"].reindex(uv.index)
    wd = (np.degrees(np.arctan2(-uv["u"], -uv["v"])) + 360.0) % 360.0
    ok = v_eq.notna() & wd.notna()
    pts = np.column_stack([wd[ok].to_numpy(), np.clip(v_eq[ok].to_numpy(), 0, 25)])
    out = pd.DataFrame(index=uv.index)
    out["p_phy_wake_kw"] = np.where(ok, f_wake(pts) * factor, np.nan)
    out["p_phy_nw_kw"] = np.where(ok, f_nw(pts) * factor, np.nan)
    out["v_eq_ms"] = v_eq
    out["wd_gefs_deg"] = wd
    return out.dropna(subset=["p_phy_wake_kw"])


def farm_obs(site: str) -> pd.Series:
    d = pd.read_parquet(CLEANED / site / f"{site}_10min_2023.parquet")
    v = d[d.valid]
    return v.groupby("timestamp_utc").p_clean_kw.sum(min_count=1).rename("p_obs_kw")


def main() -> None:
    weather = gefs_by_farm()
    uv = uv_series()
    src_curve = pd.read_parquet(COLD / "kelmarsh" / "power_curve.parquet")
    src = build("kelmarsh", 78.5, src_curve, 1.0, uv["Kelmarsh"],
                hub_weather(weather["Kelmarsh"], 78.5))
    out = OUT / "kelmarsh"
    out.mkdir(parents=True, exist_ok=True)
    src.to_parquet(out / "p_phy_2023.parquet")

    tgt_w = hub_weather(weather["Penmanshiel"], 59.0)
    for w in windows():
        curve = pd.read_parquet(COLD / w["id"] / "penmanshiel" / "power_curve.parquet")
        raw = build("penmanshiel", 59.0, curve, 1.0, uv["Penmanshiel"], tgt_w)
        vis = raw[(raw.index >= w["visible_start"]) & (raw.index < w["visible_end"])].join(
            farm_obs("penmanshiel"), how="inner")
        factor = float(np.clip(vis.p_obs_kw.sum() / vis.p_phy_wake_kw.sum(), 0.8, 1.3))
        raw = build("penmanshiel", 59.0, curve, factor, uv["Penmanshiel"], tgt_w)
        d = OUT / w["id"] / "penmanshiel"
        d.mkdir(parents=True, exist_ok=True)
        raw.to_parquet(d / "p_phy_2023.parquet")
        (d / "calibration.json").write_text(json.dumps(
            {"window": w["id"], "factor": factor, "speed": "gefs_v_eq",
             "direction": "gefs_uv_ensemble_mean"}, indent=2), encoding="utf-8")
        print(f"[{w['id']}] factor {factor:.3f}")


if __name__ == "__main__":
    main()

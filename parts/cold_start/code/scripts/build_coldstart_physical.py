"""Build cold-start P_phy for each protocol window.

Unlike `physical.py`, every learned quantity here uses only the 30-day visible
window of the target farm (adapt 25 d + calib 5 d):
  - power curve starts from the source (Kelmarsh) frozen curve and is corrected
    by a 30-day binned obs/phy ratio;
  - the ERA5 -> hub calibration is fitted on the visible window;
  - the scalar bias factor is fitted on the visible window.
The wake table is rebuilt with the corrected curve and then applied to the test
period only.

Outputs: data/physical_coldstart/<window>/penmanshiel/
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.block1 import physical as ph  # noqa: E402

CLEANED = ROOT / "data" / "cleaned"
FROZEN = ROOT / "data" / "physical_frozen"
OUT = ROOT / "data" / "physical_coldstart"
CONFIG = ROOT / "configs" / "coldstart_v1.yaml"


def windows() -> list[dict]:
    cfg = yaml.safe_load(CONFIG.read_text(encoding="utf-8"))
    out = []
    for w in cfg["windows"]:
        vis_start = pd.Timestamp(w["visible_start"])
        vis_end = vis_start + pd.Timedelta(days=cfg["split"]["visible_days"])
        out.append({
            "id": w["id"],
            "visible_start": vis_start,
            "visible_end": vis_end,
            "adapt_start": vis_start,
            "adapt_end": vis_start + pd.Timedelta(days=cfg["split"]["adapt_days"]),
            "calib_start": vis_start + pd.Timedelta(days=cfg["split"]["adapt_days"]),
            "calib_end": vis_end,
            "test_start": vis_end,
            "test_end": vis_end + pd.Timedelta(days=int(w["test_days"])),
        })
    return out


def farm_obs(site: str, year: int) -> pd.Series:
    d = pd.read_parquet(CLEANED / site / f"{site}_10min_{year}.parquet",
                        columns=["timestamp_utc", "p_clean_kw", "valid"])
    return d[d.valid].groupby("timestamp_utc")["p_clean_kw"].sum(min_count=1)


def calibrate_window(site: str, weather: pd.DataFrame, table: pd.DataFrame,
                     start: pd.Timestamp, end: pd.Timestamp) -> dict:
    d = pd.read_parquet(CLEANED / site / f"{site}_10min_2023.parquet",
                        columns=["timestamp_utc", "wind_speed_ms", "wind_dir_deg", "valid"])
    d = d[d.valid].dropna(subset=["wind_speed_ms"])
    d = d[(d.timestamp_utc >= start) & (d.timestamp_utc < end)]
    f_loss, _, _ = ph.table_interpolators(table)
    ws = np.clip(d["wind_speed_ms"].to_numpy(), 0, 25)
    wd = np.nan_to_num(d["wind_dir_deg"].to_numpy(), nan=0.0) % 360
    loss = np.clip(f_loss(np.column_stack([wd, ws])), 0.0, 0.6)
    v_free = ws / np.maximum(1 - loss, 0.1) ** (1 / 3)
    d = d.assign(v_free=v_free, hour=d.timestamp_utc.dt.floor("h"))
    farm = d.groupby("hour")["v_free"].median()
    joined = farm.to_frame().join(weather[["ws100_ms"]], how="inner").dropna()
    slope, intercept = np.polyfit(joined.ws100_ms, joined.v_free, 1)
    return {"slope": float(np.clip(slope, 0.3, 1.8)),
            "intercept": float(np.clip(intercept, -2.0, 4.0)),
            "n_hours": int(len(joined))}


def build_window(w: dict, source_curve: pd.DataFrame, phys: dict, turbines: dict,
                 overwrite: bool) -> None:
    out_dir = OUT / w["id"] / "penmanshiel"
    out_dir.mkdir(parents=True, exist_ok=True)
    target = out_dir / "p_phy_2023.parquet"
    if target.exists() and not overwrite:
        print(f"[{w['id']}] exists")
        return
    weather = ph.load_weather("penmanshiel")
    base_table = ph.build_wake_table("penmanshiel", phys, turbines, source_curve)
    calib = calibrate_window("penmanshiel", weather, base_table,
                             w["adapt_start"], w["calib_end"])

    pphy = ph.build_p_phy("penmanshiel", 2023, calib, base_table)
    obs = farm_obs("penmanshiel", 2023)
    vis = pphy[(pphy.timestamp_utc >= w["adapt_start"]) & (pphy.timestamp_utc < w["visible_end"])]
    vis = vis.set_index("timestamp_utc").join(obs.rename("p_obs"), how="inner").dropna(
        subset=["p_obs", "p_phy_wake_kw"])
    bins = np.arange(0, 26, 2.0)
    vis["bin"] = pd.cut(vis["v_eq_ms"], bins=bins, labels=bins[:-1], include_lowest=True)
    ratio = vis.groupby("bin", observed=True).apply(
        lambda g: g.p_obs.sum() / g.p_phy_wake_kw.sum() if len(g) >= 10 else np.nan,
        include_groups=False)
    ratio = ratio.reindex(bins[:-1]).astype(float)
    ratio = ratio.interpolate(limit_direction="both").fillna(1.0).clip(0.7, 1.3)
    ratio = ratio.rolling(3, center=True, min_periods=1).median()

    curve = source_curve.copy()
    curve["power_kw"] = curve["power_kw"] * np.interp(curve.ws_ms, bins[:-1], ratio.to_numpy())
    curve["power_kw"] = np.maximum.accumulate(curve["power_kw"])
    table = ph.build_wake_table("penmanshiel", phys, turbines, curve)

    pphy = ph.build_p_phy("penmanshiel", 2023, calib, table)
    vis = pphy[(pphy.timestamp_utc >= w["adapt_start"]) & (pphy.timestamp_utc < w["visible_end"])]
    vis = vis.set_index("timestamp_utc").join(obs.rename("p_obs"), how="inner").dropna(
        subset=["p_obs", "p_phy_wake_kw"])
    factor = float(np.clip(vis.p_obs.sum() / vis.p_phy_wake_kw.sum(), 0.8, 1.3))
    pphy["p_phy_wake_kw"] *= factor
    pphy["p_phy_nw_kw"] *= factor
    pphy.to_parquet(target, index=False)
    curve.to_parquet(out_dir / "power_curve.parquet", index=False)
    (out_dir / "calibration.json").write_text(json.dumps(
        {**calib, "bias_factor": factor, "window": w["id"],
         "visible_start": str(w["visible_start"]), "visible_end": str(w["visible_end"])},
        indent=2), encoding="utf-8")
    print(f"[{w['id']}] factor {factor:.3f}, calib {calib['slope']:.3f}, "
          f"test {w['test_start'].date()}..{w['test_end'].date()}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--window", default="all")
    ap.add_argument("--overwrite", action="store_true")
    args = ap.parse_args()
    phys, turbines = ph.load_config()
    source_curve = pd.read_parquet(FROZEN / "kelmarsh" / "power_curve.parquet")
    wins = windows()
    if args.window != "all":
        wins = [w for w in wins if w["id"] == args.window]
    for w in wins:
        build_window(w, source_curve, phys, turbines, args.overwrite)


if __name__ == "__main__":
    main()

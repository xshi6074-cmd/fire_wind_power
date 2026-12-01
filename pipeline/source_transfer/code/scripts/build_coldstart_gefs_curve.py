"""Fit cold-start power curves in the GEFS wind domain.

`physical_coldstart` fits curves against ERA5-calibrated hub wind, but the GEFS
experiment evaluates them at GEFS-derived `v_eq`; the domain mismatch biases
P_phy (up to +1.4 MW test bias in W1). This script refits each curve directly
against GEFS `v_eq`, for the source farm (Jan-Sep) and each target window
(visible 30 days), with source-curve fallback for sparse target bins.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from coldstart_gefs import (  # noqa: E402
    CLEANED, RATED, gefs_by_farm, hub_weather, windows,
)

OUT = ROOT / "data" / "physical_coldstart_gefs"
BINS = np.arange(0, 28, 2.0)
CENTERS = BINS[:-1] + 1.0


def fit_curve(site: str, weather: pd.DataFrame, start: pd.Timestamp, end: pd.Timestamp,
              fallback: pd.DataFrame | None, min_n: int) -> tuple[pd.DataFrame, float]:
    d = pd.read_parquet(CLEANED / site / f"{site}_10min_2023.parquet")
    v = d[d.valid].copy()
    farm = v.groupby("timestamp_utc").agg(p_obs_kw=("p_clean_kw", "sum"),
                                           n_turbines=("p_clean_kw", "size")).reset_index()
    n_full = int(farm.n_turbines.mode().iloc[0])
    farm = farm[farm.n_turbines == n_full].copy()
    farm = farm.set_index("timestamp_utc").join(weather[["v_eq"]], how="inner").dropna()
    farm = farm[(farm.index >= start) & (farm.index < end)]
    farm["p_unit"] = farm.p_obs_kw / farm.n_turbines
    farm["bin"] = pd.cut(farm.v_eq, bins=BINS, labels=CENTERS, include_lowest=True)
    g = farm.groupby("bin", observed=True).agg(p=("p_unit", "mean"), n=("p_unit", "size"))
    curve = g.p.reindex(CENTERS)
    curve = curve.where(g.n.reindex(CENTERS) >= min_n)
    if fallback is not None:
        curve = curve.fillna(pd.Series(np.interp(CENTERS, fallback.ws_ms, fallback.power_kw),
                                       index=CENTERS))
    curve = curve.interpolate(limit_direction="both").fillna(0.0)
    curve = np.maximum.accumulate(curve.to_numpy())
    curve = np.clip(curve, 0, RATED)
    out = pd.DataFrame({"ws_ms": CENTERS, "power_kw": curve})
    factor = float(np.clip(
        farm.p_obs_kw.sum() / (np.interp(farm.v_eq, CENTERS, curve) * farm.n_turbines).sum(),
        0.8, 1.3))
    return out, factor


def main() -> None:
    weather = gefs_by_farm()
    src_w = hub_weather(weather["Kelmarsh"], 78.5)
    src_curve, src_factor = fit_curve("kelmarsh", src_w, pd.Timestamp("2023-01-01"),
                                      pd.Timestamp("2023-09-01"), None, min_n=200)
    out_dir = OUT / "kelmarsh"
    out_dir.mkdir(parents=True, exist_ok=True)
    src_curve.to_parquet(out_dir / "power_curve.parquet", index=False)
    (out_dir / "calibration.json").write_text(
        json.dumps({"site": "kelmarsh", "domain": "gefs_v_eq", "factor": src_factor}, indent=2),
        encoding="utf-8")
    print(f"[kelmarsh] factor {src_factor:.3f}")

    tgt_w = hub_weather(weather["Penmanshiel"], 59.0)
    for w in windows():
        curve, factor = fit_curve("penmanshiel", tgt_w, w["visible_start"], w["visible_end"],
                                  src_curve, min_n=10)
        d = OUT / w["id"] / "penmanshiel"
        d.mkdir(parents=True, exist_ok=True)
        curve.to_parquet(d / "power_curve.parquet", index=False)
        (d / "calibration.json").write_text(
            json.dumps({"site": "penmanshiel", "window": w["id"], "domain": "gefs_v_eq",
                        "factor": factor, "visible_start": str(w["visible_start"]),
                        "visible_end": str(w["visible_end"])}, indent=2), encoding="utf-8")
        print(f"[{w['id']}] factor {factor:.3f}")


if __name__ == "__main__":
    main()

"""Build multi-layout / multi-turbine synthetic farm series (Kelmarsh background)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.block1 import layouts  # noqa: E402

OUT = ROOT / "data" / "synthetic_v2"
CUTOFF = pd.Timestamp("2023-08-02", tz="UTC")


def main() -> None:
    site, farm = "kelmarsh", "Kelmarsh"
    era5 = pd.read_parquet(ROOT / "data" / "raw" / "era5" / f"openmeteo_{site}_2016_2024.parquet")
    real = pd.read_parquet(ROOT / "data" / "kp_contract" / f"scada_{site}.parquet")
    real["timestamp_utc"] = pd.to_datetime(real.timestamp_utc, utc=True)
    r = real.groupby("timestamp_utc").wind_speed_ms.mean().dropna()
    r = r[r.index < CUTOFF]
    obs_h = r.resample("1h").mean()
    era5["timestamp_utc"] = pd.to_datetime(era5.timestamp_utc).dt.tz_localize("UTC")
    era5 = era5[era5.timestamp_utc < CUTOFF].copy()
    era_h = era5.set_index("timestamp_utc").ws100_ms.resample("1h").mean()
    j = pd.concat([era_h.rename("era"), obs_h.rename("obs")], axis=1).dropna()
    slope, intercept = np.polyfit(j.era, j.obs, 1)
    era5["ws100_ms"] = slope * era5.ws100_ms + intercept

    params = pd.read_csv(ROOT / "data" / "qa" / "nwp_error_by_lead.csv")
    params = params[params.farm == farm]
    ar1 = pd.read_csv(ROOT / "data" / "qa" / "nwp_error_ar1.csv")
    params = params.merge(ar1[ar1.farm == farm][["lead_h", "ar1"]], on="lead_h", how="left")

    for i, name in enumerate(layouts.configs()):
        s = layouts.generate(name, era5, params, r.to_numpy(), seed=11 + i)
        s["site"] = name
        s["variant"] = 11 + i
        s.to_parquet(OUT / f"t1_multi_{name}.parquet", index=False)
        print(name, len(s), round(float(s.truth.mean()), 2))


if __name__ == "__main__":
    main()

"""Per-turbine multi-layout series (2 configs x 4 turbines)."""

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
    era5 = pd.read_parquet(ROOT / "data" / "raw" / "era5" / "openmeteo_kelmarsh_2016_2024.parquet")
    real = pd.read_parquet(ROOT / "data" / "kp_contract" / "scada_kelmarsh.parquet")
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
    params = params[params.farm == "Kelmarsh"]
    ar1 = pd.read_csv(ROOT / "data" / "qa" / "nwp_error_ar1.csv")
    params = params.merge(ar1[ar1.farm == "Kelmarsh"][["lead_h", "ar1"]], on="lead_h", how="left")

    for name in ("T2_grid", "T5_rand"):
        for idx in (0, 4, 8, 12):
            s = layouts.generate_turbine(name, idx, era5, params, seed=idx + 1)
            s["site"] = f"{name}_T{idx}"
            s["variant"] = 1
            s.to_parquet(OUT / f"t1_multi_{name}_T{idx}.parquet", index=False)
            print(s.site.iloc[0], len(s), round(float(s.truth.mean()), 2))


if __name__ == "__main__":
    main()

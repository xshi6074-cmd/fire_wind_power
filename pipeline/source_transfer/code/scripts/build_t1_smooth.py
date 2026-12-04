"""Build the smooth (AR-texture) T1 corpus, for mixing with the dynamic one."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.block1 import synthetic_v2  # noqa: E402

OUT = ROOT / "data" / "synthetic_v2"
SITES = {"kelmarsh": "Kelmarsh", "penmanshiel": "Penmanshiel"}
CUTOFF = pd.Timestamp("2023-08-02", tz="UTC")


def main() -> None:
    for site, farm in SITES.items():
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

        target_ramp = float(r.diff().dropna().std())
        sigma = float((r - r.resample("1h").mean().reindex(r.index, method="ffill")).std())
        for _ in range(2):
            syn = synthetic_v2.generate(era5, params, sigma, ref=r.to_numpy(), phi_texture=0.9)
            sigma *= target_ramp / float(syn.truth.diff().dropna().std())

        frames = []
        for seed in (11, 22, 33):
            s = synthetic_v2.generate(era5, params, sigma, ref=r.to_numpy(),
                                      seed=seed, phi_texture=0.9)
            s["site"] = site
            s["variant"] = seed
            frames.append(s)
        out = pd.concat(frames, ignore_index=True)
        out.to_parquet(OUT / f"t1_{site}_smooth_2016_2024.parquet", index=False)
        print(site, len(out), "sigma", round(sigma, 3))


if __name__ == "__main__":
    main()

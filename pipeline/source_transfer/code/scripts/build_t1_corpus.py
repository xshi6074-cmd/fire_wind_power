"""Build the calibrated T1 corpus: 2 sites x 3 seeds x 2016-2024, 10-min."""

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


def spectrum_slope(x: np.ndarray, fs: float = 1 / 600) -> float:
    from scipy.signal import welch
    f, p = welch(x - x.mean(), fs=fs, nperseg=2048)
    m = (f > 1e-5) & (f < 1e-3)
    return float(np.polyfit(np.log10(f[m]), np.log10(p[m]), 1)[0])


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    report = {}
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

        sigma0 = float((r - r.resample("1h").mean().reindex(r.index, method="ffill")).std())
        target_ramp = float(r.diff().dropna().std())
        real_slope = spectrum_slope(r.to_numpy())
        best = None
        for phi in (0.6, 0.75, 0.9):
            sigma = sigma0
            for _ in range(2):
                syn = synthetic_v2.generate(era5, params, sigma, ref=r.to_numpy(),
                                            phi_texture=phi)
                ramp = float(syn.truth.diff().dropna().std())
                sigma *= target_ramp / ramp
            syn = synthetic_v2.generate(era5, params, sigma, ref=r.to_numpy(),
                                        phi_texture=phi)
            slope_syn = spectrum_slope(syn.truth.to_numpy())
            score = abs(slope_syn - real_slope)
            print(f"{site} phi={phi} sigma={sigma:.3f} slope={slope_syn:.3f}")
            if best is None or score < best[0]:
                best = (score, phi, sigma)
        _, phi, sigma = best

        frames = []
        for seed in (11, 22, 33):
            s = synthetic_v2.generate(era5, params, sigma, ref=r.to_numpy(),
                                      seed=seed, phi_texture=phi)
            s["site"] = site
            s["variant"] = seed
            frames.append(s)
        corpus = pd.concat(frames, ignore_index=True)
        corpus.to_parquet(OUT / f"t1_{site}_2016_2024.parquet", index=False)

        qs = [0.01, 0.1, 0.5, 0.9, 0.99]
        report[site] = {
            "rows": int(len(corpus)),
            "hub_calibration": [float(slope), float(intercept)],
            "sigma_texture": sigma,
            "quantiles_real": {str(q): float(r.quantile(q)) for q in qs},
            "quantiles_synth": {str(q): float(corpus.truth.quantile(q)) for q in qs},
            "ramp_std_real": target_ramp,
            "ramp_std_synth": float(corpus.truth.diff().dropna().std()),
            "spectrum_slope_real": spectrum_slope(r.to_numpy()),
            "spectrum_slope_synth": spectrum_slope(corpus.truth.to_numpy()),
            "forecast_bias": float((corpus.forecast - corpus.truth).mean()),
            "forecast_rmse": float(np.sqrt(((corpus.forecast - corpus.truth) ** 2).mean())),
        }
        print(site, json.dumps(report[site], indent=1))

    (OUT / "t1_corpus_validation.json").write_text(json.dumps(report, indent=1), encoding="utf-8")


if __name__ == "__main__":
    main()

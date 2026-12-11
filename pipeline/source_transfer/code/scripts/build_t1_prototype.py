"""Build and validate the T1 synthetic prototype (Kelmarsh, 2016-2024)."""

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


def scada_texture(site: str = "kelmarsh") -> float:
    s = pd.read_parquet(ROOT / "data" / "kp_contract" / f"scada_{site}.parquet")
    s["timestamp_utc"] = pd.to_datetime(s.timestamp_utc, utc=True)
    g = s.groupby("timestamp_utc").wind_speed_ms.mean()
    hourly = g.resample("1h").mean().reindex(g.index, method="ffill")
    return float((g - hourly).std())


def spectrum_slope(x: np.ndarray, fs: float = 1 / 600) -> float:
    from scipy.signal import welch
    f, p = welch(x - x.mean(), fs=fs, nperseg=2048)
    m = (f > 1e-5) & (f < 1e-3)
    return float(np.polyfit(np.log10(f[m]), np.log10(p[m]), 1)[0])


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    era5 = pd.read_parquet(ROOT / "data" / "raw" / "era5" / "openmeteo_kelmarsh_2016_2024.parquet")
    real0 = pd.read_parquet(ROOT / "data" / "kp_contract" / "scada_kelmarsh.parquet")
    real0["timestamp_utc"] = pd.to_datetime(real0.timestamp_utc, utc=True)
    obs_h = real0.groupby("timestamp_utc").wind_speed_ms.mean().resample("1h").mean()
    era5["timestamp_utc"] = pd.to_datetime(era5.timestamp_utc).dt.tz_localize("UTC")
    era_h = era5.set_index("timestamp_utc").ws100_ms.resample("1h").mean()
    j = pd.concat([era_h.rename("era"), obs_h.rename("obs")], axis=1).dropna()
    slope, intercept = np.polyfit(j.era, j.obs, 1)
    era5["ws100_ms"] = slope * era5.ws100_ms + intercept
    print(f"hub calibration slope={slope:.3f} intercept={intercept:.3f}")
    params = pd.read_csv(ROOT / "data" / "qa" / "nwp_error_by_lead.csv")
    params = params[params.farm == "Kelmarsh"].rename(columns={"std": "std"})
    ar1 = pd.read_csv(ROOT / "data" / "qa" / "nwp_error_ar1.csv")
    ar1 = ar1[ar1.farm == "Kelmarsh"][["lead_h", "ar1"]]
    params = params.merge(ar1, on="lead_h", how="left")

    sigma = scada_texture()
    syn = synthetic_v2.generate(era5, params, sigma)
    syn.to_parquet(OUT / "t1_kelmarsh_2016_2024.parquet", index=False)

    real = pd.read_parquet(ROOT / "data" / "kp_contract" / "scada_kelmarsh.parquet")
    real["timestamp_utc"] = pd.to_datetime(real.timestamp_utc, utc=True)
    r = real.groupby("timestamp_utc").wind_speed_ms.mean().dropna()
    qs = [0.01, 0.1, 0.5, 0.9, 0.99]
    rep = {
        "n_synthetic": int(len(syn)),
        "sigma_texture": sigma,
        "quantiles_real": {str(q): float(r.quantile(q)) for q in qs},
        "quantiles_synth": {str(q): float(syn.truth.quantile(q)) for q in qs},
        "ramp_std_real": float(r.diff().dropna().std()),
        "ramp_std_synth": float(syn.truth.diff().dropna().std()),
        "spectrum_slope_real": spectrum_slope(r.to_numpy()),
        "spectrum_slope_synth": spectrum_slope(syn.truth.to_numpy()),
        "forecast_bias": float((syn.forecast - syn.truth).mean()),
        "forecast_rmse": float(np.sqrt(((syn.forecast - syn.truth) ** 2).mean())),
    }
    (OUT / "t1_validation.json").write_text(json.dumps(rep, indent=1), encoding="utf-8")
    print(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()

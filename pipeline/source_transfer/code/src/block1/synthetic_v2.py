"""T1 prototype: long 10-min synthetic (forecast, truth) series.

Truth: ERA5 100 m wind interpolated to 10 min + AR(1) sub-hourly texture whose
std is calibrated on real SCADA 10-min residuals.
Forecast: truth + lead-dependent bias + AR(1) error, with parameters fitted on
the training period only (data/qa/nwp_error_*.csv).
"""

from __future__ import annotations

import numpy as np
import pandas as pd

RNG = np.random.default_rng(20261204)


def subhourly_texture(n: int, sigma: float, phi: float = 0.6) -> np.ndarray:
    e = RNG.normal(0, sigma, n)
    out = np.empty(n)
    out[0] = e[0]
    for i in range(1, n):
        out[i] = phi * out[i - 1] + np.sqrt(1 - phi ** 2) * e[i]
    return out


def generate(era5: pd.DataFrame, params: pd.DataFrame, sigma_texture: float,
             seed: int = 20261204) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    d = era5.copy()
    d["timestamp_utc"] = pd.to_datetime(d["timestamp_utc"])
    if d["timestamp_utc"].dt.tz is None:
        d["timestamp_utc"] = d["timestamp_utc"].dt.tz_localize("UTC")
    d = d.sort_values("timestamp_utc").set_index("timestamp_utc")
    idx = pd.date_range(d.index.min(), d.index.max(), freq="10min", tz="UTC")
    truth = d.ws100_ms.reindex(idx).interpolate("time")
    truth = truth + pd.Series(subhourly_texture(len(truth), sigma_texture), index=idx)
    truth = truth.clip(lower=0)

    lead = ((idx.hour * 6 + idx.minute // 10) // 6).astype(int)  # 1-hour lead bins
    p = params.set_index("lead_h").reindex(lead).ffill().bfill()
    err = np.empty(len(idx))
    prev = 0.0
    for i in range(len(idx)):
        phi = float(p.ar1.iloc[i]) if np.isfinite(p.ar1.iloc[i]) else 0.2
        sig = float(p["std"].iloc[i])
        prev = phi * prev + np.sqrt(max(1e-6, 1 - phi ** 2)) * rng.normal(0, sig)
        err[i] = prev
    fc = truth.to_numpy() + p.bias.to_numpy() + err
    return pd.DataFrame({"valid_time": idx, "lead_h": lead,
                         "truth": truth.to_numpy(), "forecast": fc})

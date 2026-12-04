"""T1 prototype: long 10-min synthetic (forecast, truth) series.

Truth: ERA5 100 m wind interpolated to 10 min + AR(1) sub-hourly texture,
optionally quantile-mapped to the real SCADA distribution.
Forecast: truth + lead-dependent bias + AR(1) error, parameters fitted on the
training period only.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def subhourly_texture(n: int, sigma: float, phi: float = 0.6, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    e = rng.normal(0, sigma, n)
    out = np.empty(n)
    out[0] = e[0]
    for i in range(1, n):
        out[i] = phi * out[i - 1] + np.sqrt(1 - phi ** 2) * e[i]
    return out


def quantile_map(x: np.ndarray, ref: np.ndarray, nq: int = 201) -> np.ndarray:
    qs = np.linspace(0, 1, nq)
    return np.interp(x, np.quantile(x, qs), np.quantile(ref, qs))


def generate(era5: pd.DataFrame, params: pd.DataFrame, sigma_texture: float,
             ref: np.ndarray | None = None, seed: int = 20261204,
             phi_texture: float = 0.6) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    d = era5.copy()
    d["timestamp_utc"] = pd.to_datetime(d["timestamp_utc"])
    if d["timestamp_utc"].dt.tz is None:
        d["timestamp_utc"] = d["timestamp_utc"].dt.tz_localize("UTC")
    d = d.sort_values("timestamp_utc").set_index("timestamp_utc")
    idx = pd.date_range(d.index.min(), d.index.max(), freq="10min", tz="UTC")
    truth = d.ws100_ms.reindex(idx).interpolate("time")
    truth = truth + pd.Series(subhourly_texture(len(truth), sigma_texture, phi=phi_texture, seed=seed), index=idx)
    truth = truth.clip(lower=0)
    if ref is not None:
        truth = pd.Series(quantile_map(truth.to_numpy(), ref), index=idx)

    lead = ((idx.hour * 6 + idx.minute // 10) // 6).astype(int)
    p = params.set_index("lead_h").reindex(lead).ffill().bfill()
    err = np.empty(len(idx))
    prev = 0.0
    for i in range(len(idx)):
        phi = float(p.ar1.iloc[i]) if np.isfinite(p.ar1.iloc[i]) else 0.2
        sig = float(p["std"].iloc[i])
        prev = phi * prev + np.sqrt(max(1e-6, 1 - phi ** 2)) * rng.normal(0, sig)
        err[i] = prev
    return pd.DataFrame({"valid_time": idx, "lead_h": lead,
                         "truth": truth.to_numpy(),
                         "forecast": truth.to_numpy() + p.bias.to_numpy() + err})


def calibrate(truth: np.ndarray, ref: np.ndarray, iters: int = 2) -> np.ndarray:
    x = np.asarray(truth, dtype=float)
    ref = np.asarray(ref, dtype=float)
    rd = np.diff(ref)
    for _ in range(iters):
        x = quantile_map(x, ref)
        d = np.diff(x, prepend=x[0])
        d = quantile_map(d, rd)
        d += rd.mean() - d.mean()
        x = np.cumsum(d)
        x += ref.mean() - x.mean()
    return quantile_map(x, ref)


def generate_increment(era5: pd.DataFrame, params: pd.DataFrame, ref: np.ndarray,
                       scale: float = 1.0, block: int = 6,
                       seed: int = 20261204) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    d = era5.copy()
    d["timestamp_utc"] = pd.to_datetime(d["timestamp_utc"])
    if d["timestamp_utc"].dt.tz is None:
        d["timestamp_utc"] = d["timestamp_utc"].dt.tz_localize("UTC")
    d = d.sort_values("timestamp_utc").set_index("timestamp_utc")
    idx = pd.date_range(d.index.min(), d.index.max(), freq="10min", tz="UTC")
    base = d.ws100_ms.reindex(idx).interpolate("time").to_numpy()
    rd = np.diff(np.asarray(ref, dtype=float))
    n = len(idx)
    n_blocks = int(np.ceil(n / block))
    starts = rng.integers(0, len(rd) - block, size=n_blocks)
    ds = np.concatenate([rd[s:s + block] for s in starts])[:n]
    ds = ds - ds.mean()
    tex = np.cumsum(ds)
    tex = tex - pd.Series(tex).rolling(144, center=True, min_periods=1).mean().to_numpy()
    truth = base + scale * tex
    truth = quantile_map(truth, np.asarray(ref, dtype=float))
    lead = ((idx.hour * 6 + idx.minute // 10) // 6).astype(int)
    p = params.set_index("lead_h").reindex(lead).ffill().bfill()
    err = np.empty(n)
    prev = 0.0
    for i in range(n):
        phi = float(p.ar1.iloc[i]) if np.isfinite(p.ar1.iloc[i]) else 0.2
        sig = float(p["std"].iloc[i])
        prev = phi * prev + np.sqrt(max(1e-6, 1 - phi ** 2)) * rng.normal(0, sig)
        err[i] = prev
    return pd.DataFrame({"valid_time": idx, "lead_h": lead, "truth": truth,
                         "forecast": truth + p.bias.to_numpy() + err})

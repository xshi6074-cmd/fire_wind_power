"""Synthetic farm configurations with Jensen wake losses (layout/model diversity)."""

from __future__ import annotations

import numpy as np
import pandas as pd
from py_wake.deficit_models.noj import NOJ
from py_wake.site import UniformSite
from py_wake.wind_turbines.generic_wind_turbines import GenericWindTurbine

K = 0.075
WD = np.arange(0, 360, 5.0)
WS = np.arange(0.5, 25.5, 0.5)


def grid(nx: int, ny: int, d: float, stagger: bool = False, spacing: float = 5.0):
    xs, ys = [], []
    for j in range(ny):
        for i in range(nx):
            xs.append(i * spacing * d + (spacing * d / 2 if stagger and j % 2 else 0))
            ys.append(j * spacing * d)
    return np.array(xs), np.array(ys)


def rot(xy, deg: float):
    a = np.deg2rad(deg)
    x, y = xy
    return x * np.cos(a) - y * np.sin(a), x * np.sin(a) + y * np.cos(a)


def rand(n: int, d: float, seed: int = 0):
    rng = np.random.default_rng(seed)
    return rng.uniform(0, 3000, n), rng.uniform(0, 3000, n)


def configs():
    return {
        "T2_grid": (GenericWindTurbine("T2", 90, 100, 2.0), rot(grid(10, 8, 90, spacing=2.5), 45)),
        "T2_stag": (GenericWindTurbine("T2", 90, 100, 2.0), rot(grid(10, 8, 90, stagger=True, spacing=2.5), 45)),
        "T36_grid": (GenericWindTurbine("T36", 120, 110, 3.6), rot(grid(10, 8, 120, spacing=2.5), 45)),
        "T5_rand": (GenericWindTurbine("T5", 150, 120, 5.0), rand(20, 150)),
    }


def wake_factor(turbine, xy, wd=WD, ws=WS) -> np.ndarray:
    site = UniformSite()
    x, y = xy
    wfm = NOJ(site=site, windTurbines=turbine, k=K)
    fm = wfm(x, y, wd=wd, ws=ws)
    eff = np.asarray(fm.WS_eff)  # (nturb, nwd, nws)
    return eff.mean(axis=0) / np.maximum(ws[None, :], 1e-6)


def generate(config: str, era5: pd.DataFrame, params: pd.DataFrame,
             ref: np.ndarray, seed: int = 0, scale: float = 1.0) -> pd.DataFrame:
    from src.block1 import synthetic_v2 as sv

    turbine, xy = configs()[config]
    fac = wake_factor(turbine, xy)
    rng = np.random.default_rng(seed)

    d = era5.copy()
    d["timestamp_utc"] = pd.to_datetime(d["timestamp_utc"])
    if d["timestamp_utc"].dt.tz is None:
        d["timestamp_utc"] = d["timestamp_utc"].dt.tz_localize("UTC")
    d = d.sort_values("timestamp_utc").set_index("timestamp_utc")
    idx = pd.date_range(d.index.min(), d.index.max(), freq="10min", tz="UTC")
    bg = d.ws100_ms.reindex(idx).interpolate("time").to_numpy()
    wd = d.wd100_deg.reindex(idx).interpolate("time").to_numpy() % 360

    from scipy.interpolate import RegularGridInterpolator
    interp = RegularGridInterpolator((WD, WS), fac, bounds_error=False, fill_value=None)
    wd_clip = np.clip(wd, 0, 355)
    ws_clip = np.clip(bg, 0.5, 25.4)
    f = interp(np.column_stack([wd_clip, ws_clip]))
    truth = np.clip(bg * f, 0, None)
    truth = sv.quantile_map(truth, np.asarray(ref, dtype=float))

    lead = ((idx.hour * 6 + idx.minute // 10) // 6).astype(int)
    p = params.set_index("lead_h").reindex(lead).ffill().bfill()
    err = np.empty(len(idx))
    prev = 0.0
    for i in range(len(idx)):
        phi = float(p.ar1.iloc[i]) if np.isfinite(p.ar1.iloc[i]) else 0.2
        sig = float(p["std"].iloc[i])
        prev = phi * prev + np.sqrt(max(1e-6, 1 - phi ** 2)) * rng.normal(0, sig)
        err[i] = prev
    return pd.DataFrame({"valid_time": idx, "lead_h": lead, "truth": truth,
                         "forecast": truth + p.bias.to_numpy() + err})


def generate_turbine(config: str, idx: int, era5: pd.DataFrame,
                     params: pd.DataFrame, seed: int = 0) -> pd.DataFrame:
    turbine, xy = configs()[config]
    fac = wake_factor(turbine, xy)[:, :, None]
    rng = np.random.default_rng(seed)
    d = era5.copy()
    d["timestamp_utc"] = pd.to_datetime(d["timestamp_utc"])
    if d["timestamp_utc"].dt.tz is None:
        d["timestamp_utc"] = d["timestamp_utc"].dt.tz_localize("UTC")
    d = d.sort_values("timestamp_utc").set_index("timestamp_utc")
    idxs = pd.date_range(d.index.min(), d.index.max(), freq="10min", tz="UTC")
    bg = d.ws100_ms.reindex(idxs).interpolate("time").to_numpy()
    wd = d.wd100_deg.reindex(idxs).interpolate("time").to_numpy() % 360
    f = None
    # vectorised lookup by nearest direction/speed bin
    wi = np.clip((wd / 5).round().astype(int), 0, len(WD) - 1)
    si = np.clip(((bg - 0.5) / 0.5).round().astype(int), 0, len(WS) - 1)
    truth = np.clip(bg * fac[wi, si, 0], 0, None)
    lead = ((idxs.hour * 6 + idxs.minute // 10) // 6).astype(int)
    p = params.set_index("lead_h").reindex(lead).ffill().bfill()
    err = np.empty(len(idxs)); prev = 0.0
    for i in range(len(idxs)):
        phi = float(p.ar1.iloc[i]) if np.isfinite(p.ar1.iloc[i]) else 0.2
        sig = float(p["std"].iloc[i])
        prev = phi * prev + np.sqrt(max(1e-6, 1 - phi ** 2)) * rng.normal(0, sig)
        err[i] = prev
    return pd.DataFrame({"valid_time": idxs, "lead_h": lead, "truth": truth,
                         "forecast": truth + p.bias.to_numpy() + err})

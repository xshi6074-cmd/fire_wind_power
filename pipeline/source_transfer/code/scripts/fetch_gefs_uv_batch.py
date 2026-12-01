"""Batch-cache GEFS 80 m u/v means month by month.

A single monthly `load()` takes ~11 s for 32 inits, versus ~75 s/day when the
session is opened per day. Saves one npz per init with 3-hourly leads 0-72 h.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import icechunk
import numpy as np
import pandas as pd
import xarray as xr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from gefs_p_ref import HREF, farm_points  # noqa: E402

OUT = ROOT / "data" / "raw" / "gefs_2023_uv"
FARMS = ("Kelmarsh", "Penmanshiel")
VARS = ["wind_u_80m", "wind_v_80m"]


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    pts = farm_points()
    repo = icechunk.Repository.open(icechunk.http_storage(HREF))
    session = repo.readonly_session("main")
    ds = xr.open_zarr(session.store, chunks=None)
    points = ds[VARS].sel(
        latitude=xr.DataArray([pts[f][0] for f in FARMS], dims="farm"),
        longitude=xr.DataArray([pts[f][1] for f in FARMS], dims="farm"),
        method="nearest",
    )
    months = pd.date_range("2022-12-01", "2024-01-01", freq="MS")
    for start, end in zip(months[:-1], months[1:]):
        t0 = time.time()
        sub = points.sel(init_time=slice(start, end)).isel(lead_time=slice(0, 25)).load()
        for init in sub.init_time.values:
            day = pd.Timestamp(init).strftime("%Y-%m-%d")
            path = OUT / f"{day}.npz"
            if path.exists():
                continue
            block = sub.sel(init_time=init)
            arrays = {}
            for i, farm in enumerate(FARMS):
                for var in VARS:
                    key = "u" if "u_80" in var else "v"
                    arrays[f"{farm}|{key}_mean"] = block[var].isel(farm=i).values.astype("float32")
            np.savez_compressed(path, **arrays)
        print(f"{start:%Y-%m} {len(sub.init_time)} inits, {time.time()-t0:.1f}s", flush=True)
        del sub


if __name__ == "__main__":
    main()

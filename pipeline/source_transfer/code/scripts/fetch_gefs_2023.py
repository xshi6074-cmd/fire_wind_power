"""Cache GEFS 80 m ensemble series for every 2023 day (two farm points).

Sequential and resumable: one small npz per day with 10-min series over 0-72 h
(speed/temp/pressure ensemble means). Existing files are skipped, so the job
can be stopped and restarted at any time.
"""

from __future__ import annotations

import gc
import sys
import time
from pathlib import Path

import icechunk
import numpy as np
import pandas as pd
import xarray as xr

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
from gefs_p_ref import HREF, VARS, farm_points  # noqa: E402

OUT = ROOT / "data" / "raw" / "gefs_2023"
FARMS = ("Kelmarsh", "Penmanshiel")
GRID_H = np.arange(0, 72 + 1e-6, 1 / 6)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    days = [d.strftime("%Y-%m-%d") for d in pd.date_range("2022-12-31", "2023-12-31", freq="D")]
    todo = [d for d in days if not (OUT / f"{d}.npz").exists()]
    print(f"todo {len(todo)} / {len(days)}", flush=True)
    if not todo:
        return
    pts = farm_points()
    repo = icechunk.Repository.open(icechunk.http_storage(HREF))
    session = repo.readonly_session("main")
    ds = xr.open_zarr(session.store, chunks=None)
    points = ds[VARS].sel(
        latitude=xr.DataArray([pts[f][0] for f in FARMS], dims="farm"),
        longitude=xr.DataArray([pts[f][1] for f in FARMS], dims="farm"),
        method="nearest",
    )
    for n, key in enumerate(todo, 1):
        path = OUT / f"{key}.npz"
        for attempt in range(3):
            try:
                sub = points.sel(init_time=f"{key}T00:00:00").isel(lead_time=slice(0, 25)).load()
                lead_h = sub.lead_time.values / np.timedelta64(1, "h")
                arrays = {}
                for i, farm in enumerate(FARMS):
                    s = sub.isel(farm=i)
                    u = np.stack([np.interp(GRID_H, lead_h, s["wind_u_80m"].isel(ensemble_member=m).values) for m in range(31)])
                    v = np.stack([np.interp(GRID_H, lead_h, s["wind_v_80m"].isel(ensemble_member=m).values) for m in range(31)])
                    t = np.stack([np.interp(GRID_H, lead_h, s["temperature_80m"].isel(ensemble_member=m).values) for m in range(31)])
                    p = np.stack([np.interp(GRID_H, lead_h, s["pressure_80m"].isel(ensemble_member=m).values) for m in range(31)])
                    arrays[f"{farm}|speed"] = np.sqrt(u ** 2 + v ** 2).mean(axis=0).astype("float32")
                    arrays[f"{farm}|temp"] = t.mean(axis=0).astype("float32")
                    arrays[f"{farm}|pres"] = p.mean(axis=0).astype("float32")
                np.savez_compressed(path, **arrays)
                print(f"[{n}/{len(todo)}] {key} ok", flush=True)
                del sub, arrays
                gc.collect()
                break
            except Exception as exc:
                if attempt == 2:
                    print(f"[{n}/{len(todo)}] {key} FAILED {exc!r}", flush=True)
                    raise
                time.sleep(5)


if __name__ == "__main__":
    main()

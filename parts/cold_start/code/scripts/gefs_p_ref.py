"""Route B step 1: fetch GEFS 80 m forecasts for the frozen days and score P_ref.

Data: dynamical.org `noaa-gefs-forecast-35-day` icechunk archive, 31 members,
3-hourly leads. Availability follows the teammate's rule: a run is usable once
it is 7 h old, so origins 00-06Z fall back to the previous day's 00Z run.
Each member is interpolated to 10 min, wind speed is computed per member, then
ensemble means feed the aligned physical reference.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import icechunk
import numpy as np
import pandas as pd
import xarray as xr
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
TEAM_CODE = ROOT / "_team" / "parts" / "wind_prediction" / "code"
sys.path.insert(0, str(TEAM_CODE))

from kp_basefit.common import load_config  # noqa: E402
from kp_basefit.score import write_outputs  # noqa: E402
from align_teammate_physical import FARMS, reference_power, site_metadata  # noqa: E402

HREF = "https://dynamical-noaa-gefs.s3.us-west-2.amazonaws.com/noaa-gefs-forecast-35-day/v0.2.0.icechunk"
VARS = ["wind_u_80m", "wind_v_80m", "temperature_80m", "pressure_80m"]
FROZEN_DAYS = ["2023-02-08", "2023-05-08", "2023-08-08", "2023-11-08"]
AVAILABILITY_HOURS = 6
OUT = ROOT / "data" / "raw" / "gefs_frozen"
RESULTS = ROOT / "results" / "block1" / "gefs_p_ref"
STEP = pd.Timedelta(minutes=10)
HORIZON = 144


def farm_points() -> dict[str, tuple[float, float]]:
    p = yaml.safe_load((ROOT / "configs" / "turbine_params.yaml").read_text(encoding="utf-8"))
    return {
        farm: (
            float(np.mean([r["latitude"] for r in p[cfg["site"]]["layout"]])),
            float(np.mean([r["longitude"] for r in p[cfg["site"]]["layout"]])),
        )
        for farm, cfg in FARMS.items()
    }


def fetch_day(ds_points: xr.Dataset, day: str) -> dict:
    sub = ds_points.sel(init_time=f"{day}T00:00:00").isel(lead_time=slice(0, 25)).load()
    lead_h = sub.lead_time.values / np.timedelta64(1, "h")
    grid_h = np.arange(0, 72 + 1e-6, 1 / 6)
    out = {}
    for i, farm in enumerate(FARMS):
        s = sub.isel(farm=i)
        fields = {}
        for var in ("wind_u_80m", "wind_v_80m", "temperature_80m", "pressure_80m"):
            fields[var] = np.stack([
                np.interp(grid_h, lead_h, s[var].isel(ensemble_member=m).values)
                for m in range(31)
            ])
        speed = np.sqrt(fields["wind_u_80m"] ** 2 + fields["wind_v_80m"] ** 2).mean(axis=0)
        out[farm] = {
            "speed": speed,
            "temp": fields["temperature_80m"].mean(axis=0),
            "pres": fields["pressure_80m"].mean(axis=0),
        }
    return out


def build_predictions(series: dict[str, dict]) -> pd.DataFrame:
    meta = site_metadata()
    obs = {}
    for farm, cfg in FARMS.items():
        cleaned = pd.read_parquet(
            ROOT / "data" / "cleaned" / cfg["site"] / f"{cfg['site']}_10min_2023.parquet",
            columns=["timestamp_utc", "turbine_id", "p_clean_kw", "valid"],
        )
        obs[farm] = {
            tid: part.set_index("timestamp_utc")["p_clean_kw"]
            for tid, part in cleaned.groupby("turbine_id")
        }
    rows = []
    for day in FROZEN_DAYS:
        base = pd.Timestamp(day)
        for hour in range(24):
            origin = base + pd.Timedelta(hours=hour)
            init = base if hour >= AVAILABILITY_HOURS else base - pd.Timedelta(days=1)
            start = int(round((origin - init) / STEP))
            sl = slice(start, start + HORIZON)
            valid_times = pd.date_range(origin + STEP, periods=HORIZON, freq=STEP)
            for farm in FARMS:
                run = series[str(init.date())][farm]
                for tid in sorted(obs[farm]):
                    m = meta[(farm, tid)]
                    pred = reference_power(
                        run["speed"][sl], run["temp"][sl], run["pres"][sl],
                        m["model"], m["hub"], m["rated"],
                    )
                    y = obs[farm][tid].reindex(valid_times).to_numpy()
                    rows.append(pd.DataFrame({
                        "target": "power", "method": "physical_ref_gefs",
                        "farm": farm, "turbine": tid, "origin": origin,
                        "valid_time": valid_times,
                        "lead_hours": (valid_times - origin) / pd.Timedelta(hours=1),
                        "pred": pred, "obs": y,
                        "label_valid": np.isfinite(y),
                        "rated_power_kw": m["rated"],
                    }))
    return pd.concat(rows, ignore_index=True)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    days = sorted({(pd.Timestamp(d) - pd.Timedelta(days=1)).date() for d in FROZEN_DAYS} |
                  {pd.Timestamp(d).date() for d in FROZEN_DAYS})
    cache = OUT / "series_v2.npz"
    if cache.exists():
        z = np.load(cache)
        series = {str(d): {f: {k: z[f"{d}|{f}|{k}"] for k in ("speed", "temp", "pres")} for f in FARMS} for d in days}
        print(f"loaded cached {cache}")
    else:
        pts = farm_points()
        repo = icechunk.Repository.open(icechunk.http_storage(HREF))
        session = repo.readonly_session("main")
        ds = xr.open_zarr(session.store, chunks=None)
        ds_points = ds[VARS].sel(
            latitude=xr.DataArray([pts[f][0] for f in FARMS], dims="farm"),
            longitude=xr.DataArray([pts[f][1] for f in FARMS], dims="farm"),
            method="nearest",
        )
        series = {}
        for day in days:
            series[str(day)] = fetch_day(ds_points, str(day))
            print(f"fetched {day}", flush=True)
        store = {f"{d}|{f}|{k}": series[str(d)][f][k] for d in days for f in FARMS for k in ("speed", "temp", "pres")}
        np.savez_compressed(cache, **store)
        (OUT / "source.json").write_text(json.dumps({
            "href": HREF, "init_time": "00Z", "members": 31, "lead_hours": "0-72",
            "variables": VARS, "days": [str(d) for d in days], "availability_hours": AVAILABILITY_HOURS,
        }, indent=1), encoding="utf-8")

    pred = build_predictions(series)
    pred.to_parquet(OUT / "_gefs_p_ref_predictions.parquet", index=False)
    RESULTS.mkdir(parents=True, exist_ok=True)
    cfg = load_config(str(TEAM_CODE / "kp_basefit" / "config.json"))
    write_outputs(cfg, OUT / "_gefs_p_ref_predictions.parquet", RESULTS)
    farm = pd.read_csv(RESULTS / "metrics_farm.csv")
    print(farm[farm["mask"] == "own_mask"][["farm", "lead_bin", "rmse", "mae", "nrmse"]].round(1).to_string(index=False))


if __name__ == "__main__":
    main()

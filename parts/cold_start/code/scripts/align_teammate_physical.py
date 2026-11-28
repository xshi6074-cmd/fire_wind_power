"""Route A: teammate-aligned physical reference (manufacturer curve + ERA5).

Reproduces their `physical_reference.reference_power` (windpowerlib, fixed
shear 1/7, density correction) but drives it with ERA5 instead of GEFS, on
their frozen test days and scoring protocol (`kp_basefit/score.py`).

Outputs:
  data/features/_align_physical_predictions.parquet
  results/block1/align_physical/metrics_farm.csv
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
TEAM_CODE = ROOT / "_team" / "parts" / "wind_prediction" / "code"
sys.path.insert(0, str(TEAM_CODE))

from kp_basefit.score import write_outputs  # noqa: E402
from kp_basefit.common import load_config  # noqa: E402

import windpowerlib  # noqa: E402
from windpowerlib import density, power_output, temperature, wind_speed  # noqa: E402

CLEANED = ROOT / "data" / "cleaned"
RAW = ROOT / "data" / "raw" / "era5"
OUT = ROOT / "data" / "features"
RESULTS = ROOT / "results" / "block1" / "align_physical"
CURVES = json.loads((ROOT / "configs" / "manufacturer_curves.json").read_text(encoding="utf-8"))["models"]

FARMS = {
    "Kelmarsh": {"site": "kelmarsh", "rated": 2050.0},
    "Penmanshiel": {"site": "penmanshiel", "rated": 2050.0},
}
FROZEN_DAYS = ["2023-02-08", "2023-05-08", "2023-08-08", "2023-11-08"]
STEP = pd.Timedelta(minutes=10)
HORIZON = 144
ALPHA = 1.0 / 7.0


def reference_power(speed80, temp80_c, pressure80_pa, model, hub_height, rated):
    c = CURVES[model]
    shape = np.broadcast(speed80, temp80_c, pressure80_pa).shape
    speed = np.broadcast_to(np.asarray(speed80, float), shape).ravel()
    t = np.broadcast_to(np.asarray(temp80_c, float), shape).ravel()
    p = np.broadcast_to(np.asarray(pressure80_pa, float), shape).ravel()

    vhub = wind_speed.hellman(speed, 80, float(hub_height), hellman_exponent=ALPHA)
    thub = temperature.linear_gradient(t + 273.15, 80, float(hub_height))
    rho = density.ideal_gas(p, 80, float(hub_height), thub)

    x = np.r_[np.asarray(c["wind_speed_ms"], float), 100.0]
    values = np.r_[np.asarray(c["power_kw"], float), c["reference_rating_kw"]] * 1000
    power = power_output.power_curve(vhub, x, values, density=rho, density_correction=True) / 1000
    power *= float(rated) / c["reference_rating_kw"]
    power = np.where((vhub < c["cut_in_ms"]) | (vhub >= c["cut_out_ms"]), 0.0, power)
    return np.clip(power, 0, float(rated)).reshape(shape)


def site_metadata() -> dict[str, dict]:
    params = yaml.safe_load((ROOT / "configs" / "turbine_params.yaml").read_text(encoding="utf-8"))
    meta = {}
    for farm, cfg in FARMS.items():
        site = cfg["site"]
        model = params[site]["model"]
        rated = float(params[site]["rated_power"])
        for row in params[site]["layout"]:
            meta[(farm, row["id"])] = {
                "model": model,
                "hub": float(row["z"]),
                "rated": rated,
            }
    return meta


def load_weather(site: str) -> pd.DataFrame:
    w = pd.read_parquet(RAW / f"openmeteo_{site}_2016_2024.parquet")
    w = w[(w["timestamp_utc"] >= "2023-01-01") & (w["timestamp_utc"] < "2024-01-01")]
    w = w.set_index("timestamp_utc").sort_index()
    # ERA5 100 m -> 80 m with the same fixed shear as the reference; 2 m -> 80 m
    w["v80"] = w["ws100_ms"] * (80.0 / 100.0) ** ALPHA
    w["t80"] = w["temp_c"] - 0.0065 * (80.0 - 2.0)
    w["p80"] = w["pressure_pa"] - 12.5 * 80.0
    return w[["v80", "t80", "p80"]]


def build_predictions() -> pd.DataFrame:
    meta = site_metadata()
    rows = []
    for farm, cfg in FARMS.items():
        site = cfg["site"]
        weather = load_weather(site)
        hours = pd.date_range("2023-01-01", "2023-12-31 23:00", freq="h")
        v80 = weather["v80"].reindex(hours).to_numpy()
        t80 = weather["t80"].reindex(hours).to_numpy()
        p80 = weather["p80"].reindex(hours).to_numpy()
        hour_pos = {t: i for i, t in enumerate(hours)}

        cleaned = pd.read_parquet(
            CLEANED / site / f"{site}_10min_2023.parquet",
            columns=["timestamp_utc", "turbine_id", "p_clean_kw", "valid"],
        )
        obs_by_turbine = {
            tid: part.set_index("timestamp_utc")["p_clean_kw"]
            for tid, part in cleaned.groupby("turbine_id")
        }

        for day in FROZEN_DAYS:
            day_hours = pd.date_range(day, periods=24, freq="h")
            for origin in day_hours:
                i0 = hour_pos[origin]
                valid_times = pd.date_range(origin + STEP, periods=HORIZON, freq=STEP)
                # linear interpolation of hourly weather onto the 144 valid times
                pos = i0 + np.arange(1, HORIZON + 1) / 6.0
                vi = np.interp(pos, np.arange(len(hours)), v80)
                ti = np.interp(pos, np.arange(len(hours)), t80)
                pi = np.interp(pos, np.arange(len(hours)), p80)
                for tid in sorted(obs_by_turbine):
                    m = meta[(farm, tid)]
                    pred = reference_power(vi, ti, pi, m["model"], m["hub"], m["rated"])
                    obs = obs_by_turbine[tid].reindex(valid_times).to_numpy()
                    rows.append(
                        pd.DataFrame(
                            {
                                "target": "power",
                                "method": "physical_ref_era5",
                                "farm": farm,
                                "turbine": tid,
                                "origin": origin,
                                "valid_time": valid_times,
                                "lead_hours": (valid_times - origin) / pd.Timedelta(hours=1),
                                "pred": pred,
                                "obs": obs,
                                "label_valid": np.isfinite(obs) & obs.notna() if hasattr(obs, "notna") else np.isfinite(obs),
                                "rated_power_kw": m["rated"],
                            }
                        )
                    )
    return pd.concat(rows, ignore_index=True)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    RESULTS.mkdir(parents=True, exist_ok=True)
    pred = build_predictions()
    pred["label_valid"] = pred["label_valid"].fillna(False).astype(bool)
    path = OUT / "_align_physical_predictions.parquet"
    pred.to_parquet(path, index=False)
    cfg = load_config(str(TEAM_CODE / "kp_basefit" / "config.json"))
    result = write_outputs(cfg, path, RESULTS)
    farm = pd.read_csv(RESULTS / "metrics_farm.csv")
    print(farm[farm["mask"] == "own_mask"].to_string(index=False))
    print(json.dumps({k: v["own_mask"]["farm"] for k, v in result["farm_metrics"].items()}, indent=1)[:800])


if __name__ == "__main__":
    main()

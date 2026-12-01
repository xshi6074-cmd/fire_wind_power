"""Block 1 / Phase 5: synthetic pretraining samples.

Generates a family of *virtual* wind farms with different layouts, turbine
types and sizes, drives them with ERA5-derived weather, and corrupts the
physics output with SCADA-like effects (noise, outages, curtailment, icing).

The result is a physics-consistent pretraining corpus: every sample knows the
farm configuration, the no-wake expectation, the wake loss and the corrupted
"observed" power.

Usage
-----
    python -m src.block1.synthetic --farms 12 --hours 17520 --seed 42
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[2]
PHYSICAL = ROOT / "data" / "physical"
SYNTHETIC = ROOT / "data" / "synthetic"
RAW = ROOT / "data" / "raw"
CONFIG = ROOT / "configs"


def load_curves() -> dict[str, pd.DataFrame]:
    return {
        "MM92": pd.read_parquet(PHYSICAL / "kelmarsh" / "power_curve.parquet"),
        "MM82": pd.read_parquet(PHYSICAL / "penmanshiel" / "power_curve.parquet"),
    }


def load_weather(site: str) -> pd.DataFrame:
    path = RAW / "era5" / f"openmeteo_{site}_2016_2024.parquet"
    df = pd.read_parquet(path)
    return df.sort_values("timestamp_utc").reset_index(drop=True)


def load_calibration(site: str) -> dict:
    return json.loads((PHYSICAL / site / "calibration.json").read_text(encoding="utf-8"))


def generate_layout(kind: str, n: int, diameter: float, spacing: float, angle_deg: float,
                    rng: np.random.Generator) -> np.ndarray:
    """Return (n, 2) local coordinates in metres."""
    s = spacing * diameter
    if kind == "line":
        xy = np.column_stack([np.arange(n) * s, np.zeros(n)])
    elif kind == "grid":
        cols = int(np.ceil(np.sqrt(n)))
        rows = int(np.ceil(n / cols))
        xs, ys = np.meshgrid(np.arange(cols) * s, np.arange(rows) * s)
        xy = np.column_stack([xs.ravel(), ys.ravel()])[:n]
    elif kind == "staggered":
        rows = np.array([0, 1] * n)[:n]
        idx = np.arange(n)
        xy = np.column_stack([idx * s, rows * s * 0.5])
    else:  # cluster
        xy = rng.uniform(0, s * np.sqrt(n), size=(n, 2))
    theta = np.deg2rad(angle_deg)
    rot = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
    xy = xy @ rot.T
    return xy - xy.mean(axis=0)


def build_table(cfg: dict, curve: pd.DataFrame, phys: dict) -> tuple[np.ndarray, np.ndarray]:
    from py_wake import NOJ
    from py_wake.site import UniformSite
    from py_wake.wind_turbines import WindTurbine
    from py_wake.wind_turbines.power_ct_functions import PowerCtTabular

    ws_curve = curve["ws_ms"].to_numpy()
    power_w = curve["power_kw"].to_numpy() * 1e3
    wt = WindTurbine(
        cfg["turbine"], cfg["diameter"], cfg["hub_height"],
        PowerCtTabular(ws_curve, power_w, "W", np.full_like(ws_curve, 0.8)),
    )
    model = NOJ(UniformSite(p_wd=[1], ti=0.06), wt, k=phys["wake"]["k"])
    wd = np.arange(0, 360, 10.0)
    ws = np.arange(0, 25.5, 1.0)
    sim = model(np.asarray(cfg["x"]), np.asarray(cfg["y"]), wd=wd, ws=ws)
    p_wake = sim.Power.sum("wt").values / 1e3
    p_nw = np.tile(np.interp(ws, ws_curve, power_w) / 1e3 * cfg["n"], (len(wd), 1))
    return p_wake, p_nw, wd, ws


def sample_weather(site: str, hours: int, rng: np.random.Generator) -> pd.DataFrame:
    weather = load_weather(site)
    calib = load_calibration(site)
    start = int(rng.integers(0, max(1, len(weather) - hours)))
    chunk = weather.iloc[start:start + hours].copy().reset_index(drop=True)
    chunk["v_hub_ms"] = np.clip(
        calib["slope"] * chunk["ws100_ms"].to_numpy() + calib["intercept"], 0.0, None
    )
    return chunk


def corrupt(p_wake: np.ndarray, p_nw: np.ndarray, temp_c: np.ndarray,
            ws: np.ndarray, rated_total: float, rng: np.random.Generator,
            farm_bias: float) -> tuple[np.ndarray, dict]:
    n = len(p_wake)
    p = p_wake * farm_bias
    p *= rng.lognormal(mean=0.0, sigma=0.04, size=n)

    available = np.ones(n, dtype=bool)
    for _ in range(int(rng.integers(0, 7))):
        start = int(rng.integers(0, max(1, n - 168)))
        length = int(rng.integers(12, 169))
        available[start:start + length] = False

    curtailed = np.zeros(n, dtype=bool)
    for _ in range(int(rng.integers(1, 7))):
        start = int(rng.integers(0, max(1, n - 96)))
        length = int(rng.integers(6, 97))
        cap = float(rng.uniform(0.3, 0.8))
        p[start:start + length] *= cap
        curtailed[start:start + length] = True

    icing = (temp_c <= 0.0) & (ws >= 3.0) & (rng.random(n) < 0.15)
    p[icing] *= rng.uniform(0.6, 0.9, size=int(icing.sum())) if icing.any() else 1.0

    p = np.clip(p, 0.0, rated_total)
    p[~available] = 0.0
    effects = {
        "availability": float(available.mean()),
        "curtailment": float(curtailed.mean()),
        "icing": float(icing.mean()),
    }
    return p, effects


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--farms", type=int, default=12)
    parser.add_argument("--hours", type=int, default=17520)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    rng = np.random.default_rng(args.seed)
    phys = yaml.safe_load((CONFIG / "physical.yaml").read_text(encoding="utf-8"))
    params = yaml.safe_load((CONFIG / "turbine_params.yaml").read_text(encoding="utf-8"))
    curves = load_curves()
    SYNTHETIC.mkdir(parents=True, exist_ok=True)

    meta = []
    for i in range(args.farms):
        turbine = "MM92" if rng.random() < 0.5 else "MM82"
        base = params["kelmarsh" if turbine == "MM92" else "penmanshiel"]
        n = int(rng.integers(6, 17))
        kind = ["line", "grid", "staggered", "cluster"][int(rng.integers(0, 4))]
        spacing = float(rng.uniform(3.0, 7.0))
        angle = float(rng.uniform(0, 180))
        xy = generate_layout(kind, n, base["rotor_diameter"], spacing, angle, rng)
        cfg = {
            "farm_id": f"syn{i:02d}",
            "turbine": turbine,
            "hub_height": base["hub_height"],
            "diameter": base["rotor_diameter"],
            "n": n,
            "x": xy[:, 0].tolist(),
            "y": xy[:, 1].tolist(),
            "layout": kind,
            "spacing_d": round(spacing, 2),
            "angle_deg": round(angle, 1),
        }
        p_wake, p_nw, wd_grid, ws_grid = build_table(cfg, curves[turbine], phys)

        site = "kelmarsh" if turbine == "MM92" else "penmanshiel"
        weather = sample_weather(site, args.hours, rng)
        wd = weather["wd100_deg"].to_numpy() % 360
        rho = np.clip(
            weather["pressure_pa"].to_numpy()
            / (287.05 * (weather["temp_c"].to_numpy() + 273.15)), 1.0, 1.4
        )
        ws = np.clip(weather["v_hub_ms"].to_numpy() * (rho / 1.225) ** (1.0 / 3.0), 0, 25)

        from scipy.interpolate import RegularGridInterpolator

        f_wake = RegularGridInterpolator((wd_grid, ws_grid), p_wake, bounds_error=False,
                                         fill_value=None)
        f_nw = RegularGridInterpolator((wd_grid, ws_grid), p_nw, bounds_error=False,
                                       fill_value=None)
        pts = np.column_stack([wd, ws])
        p_wake_i = f_wake(pts)
        p_nw_i = f_nw(pts)
        rated_total = n * base["rated_power"]

        p_syn, effects = corrupt(
            p_wake_i, p_nw_i, weather["temp_c"].to_numpy(), ws, rated_total, rng,
            farm_bias=float(rng.uniform(0.95, 1.05)),
        )

        frame = pd.DataFrame(
            {
                "farm_id": cfg["farm_id"],
                "timestamp_utc": weather["timestamp_utc"],
                "turbine": turbine,
                "n_turbines": n,
                "layout": kind,
                "spacing_d": cfg["spacing_d"],
                "angle_deg": cfg["angle_deg"],
                "ws_hub_ms": ws,
                "wd_deg": wd,
                "rho_kg_m3": rho,
                "p_phy_nw_kw": p_nw_i,
                "p_phy_wake_kw": p_wake_i,
                "wake_loss": 1 - p_wake_i / np.where(p_nw_i > 0, p_nw_i, np.nan),
                "p_syn_kw": p_syn,
            }
        )
        frame["wake_loss"] = frame["wake_loss"].fillna(0.0)
        frame.to_parquet(SYNTHETIC / f"{cfg['farm_id']}.parquet", index=False)

        meta.append(
            {
                **{k: cfg[k] for k in ("farm_id", "turbine", "n", "layout",
                                       "spacing_d", "angle_deg")},
                "orientation_deg": angle,
                "wake_loss_mean": round(float(np.nanmean(
                    1 - p_wake / np.where(p_nw > 0, p_nw, np.nan))), 4),
                **effects,
            }
        )
        print(f"  [{cfg['farm_id']}] {turbine} n={n} {kind} spacing={spacing:.1f}D "
              f"wake_loss={meta[-1]['wake_loss_mean']:.1%}")

    pd.DataFrame(meta).to_csv(SYNTHETIC / "_farms.csv", index=False)
    print(f"\n{args.farms} synthetic farms -> {SYNTHETIC}")


if __name__ == "__main__":
    main()

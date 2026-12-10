"""Physical feature table and similarity for wind farms.

Features are grouped into terrain / climate / farm / power. Distances use
physically meaningful scales so the result can be interpreted without a
large training set.
"""

from __future__ import annotations

import json
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy.spatial import ConvexHull
from scipy.stats import weibull_min
from scipy.special import gamma

ROOT = Path(__file__).resolve().parents[2]
CLEAN = ROOT / "data" / "cleaned"
ERA5 = ROOT / "data" / "raw" / "era5"
OUT = ROOT / "data" / "physical"


def terrain_grid(lat: float, lon: float, n: int = 5, dlat: float = 0.02,
                 dlon: float = 0.03) -> dict:
    lats = [lat + (i - (n - 1) / 2) * dlat for i in range(n)]
    lons = [lon + (j - (n - 1) / 2) * dlon for j in range(n)]
    la = ",".join(f"{v:.5f}" for v in lats for _ in lons)
    lo = ",".join(f"{v:.5f}" for _ in lats for v in lons)
    url = ("https://api.open-meteo.com/v1/elevation?latitude=" + la +
           "&longitude=" + lo)
    with urllib.request.urlopen(url, timeout=60) as fh:
        elev = np.array(json.loads(fh.read())["elevation"], dtype=float).reshape(n, n)
    dy = dlat * 111320.0
    dx = dlon * 111320.0 * np.cos(np.deg2rad(lat))
    gy, gx = np.gradient(elev, dy, dx)
    slope = np.degrees(np.arctan(np.hypot(gx, gy)))
    tri = np.mean(np.abs(elev[:, 1:] - elev[:, :-1])) + \
        np.mean(np.abs(elev[1:, :] - elev[:-1, :]))
    return {
        "elev_mean_m": float(elev.mean()),
        "elev_std_m": float(elev.std()),
        "elev_range_m": float(elev.max() - elev.min()),
        "slope_mean_deg": float(slope.mean()),
        "tri_m": float(tri / 2),
    }


def climate_features(site: str, path: Path | None = None,
                     cutoff: pd.Timestamp | None = None, rated: float = 2050.0) -> dict:
    path = path or (CLEAN / site / f"{site}_10min_2023.parquet")
    d = pd.read_parquet(path)
    d["timestamp_utc"] = pd.to_datetime(d.timestamp_utc, utc=True)
    if cutoff is not None:
        d = d[d.timestamp_utc < cutoff]
    g = d.groupby("timestamp_utc").agg(
        ws=("wind_speed_ms", "mean"), wd=("wind_dir_deg", "mean"),
        p=("p_clean_kw", "sum"), temp=("ambient_temp_c", "mean")).dropna(subset=["ws", "wd", "p"])
    ws = g.ws.to_numpy()
    try:
        a, k = weibull_min.fit(ws, floc=0)[2], weibull_min.fit(ws, floc=0)[0]
        a, k = float(a), float(k)
    except Exception:
        cv = float(ws.std() / ws.mean())
        k = float(max(0.5, min(10.0, cv ** -1.086)))
        a = float(ws.mean() / gamma(1.0 + 1.0 / k))

    rose = np.histogram((g.wd % 360), bins=np.arange(0, 361, 30))[0].astype(float)
    rose /= rose.sum()

    d = d.sort_values(["turbine_id", "timestamp_utc"]).copy()
    d["resid"] = d.groupby("turbine_id").wind_speed_ms.transform(
        lambda s: s - s.rolling(18, center=True, min_periods=18).mean())
    ti_raw = d.groupby("turbine_id").wind_speed_ms.agg(["std", "mean"])
    ti_raw = float((ti_raw["std"] / ti_raw["mean"]).mean())
    ti_hf = d.groupby("turbine_id").agg(r=("resid", "std"), m=("wind_speed_ms", "mean"))
    ti = float((ti_hf.r / ti_hf.m).mean())

    e = ERA5 / f"openmeteo_{site}_2016_2024.parquet"
    if e.exists():
        e = pd.read_parquet(e)
        e["timestamp_utc"] = pd.to_datetime(e.timestamp_utc).dt.tz_localize("UTC")
        e = e[(e.timestamp_utc >= g.index.min()) & (e.timestamp_utc <= g.index.max())]
        alpha = float(np.mean(np.log(e.ws100_ms / e.ws10_ms) / np.log(10.0)))
        rho = float(np.mean(e.pressure_pa / (287.05 * (e.temp_c + 273.15))))
    else:
        alpha, rho = np.nan, np.nan

    hourly = g.ws.resample("1h").mean()
    diurnal = float(hourly.groupby(hourly.index.hour).mean().max() -
                    hourly.groupby(hourly.index.hour).mean().min())
    monthly = g.ws.resample("MS").mean()
    seasonal = float(monthly.max() - monthly.min())
    diff = np.abs(np.diff(ws))
    ac1 = float(np.corrcoef(ws[:-1], ws[1:])[0, 1])
    ac6 = float(pd.Series(ws).autocorr(6))
    ac144 = float(pd.Series(ws).autocorr(144))

    from scipy.signal import welch
    f, p = welch(ws - ws.mean(), fs=1 / 600, nperseg=2048)
    m = (f > 1e-5) & (f < 1e-3)
    slope = float(np.polyfit(np.log10(f[m]), np.log10(p[m]), 1)[0])

    return {
        "ws_mean": float(ws.mean()),
        "weibull_A": a,
        "weibull_k": k,
        "rose": rose.tolist(),
        "ti": ti,
        "ti_raw": ti_raw,
        "shear_alpha": alpha,
        "density_kgm3": rho,
        "diurnal_amp": diurnal,
        "seasonal_amp": seasonal,
        "ramp_q95": float(np.quantile(diff, 0.95)),
        "ramp_q99": float(np.quantile(diff, 0.99)),
        "ac1": ac1,
        "ac6": ac6,
        "ac144": ac144,
        "psd_slope": slope,
        "cf": float((g.p / (d.turbine_id.nunique() * rated)).mean()),
        "mean_power_kw": float(g.p.mean()),
    }


def farm_features(cfg: dict) -> dict:
    xy = np.array([[t["x"], t["y"]] for t in cfg["layout"]], float)
    area = float(ConvexHull(xy).volume / 1e6)  # 2D hull area in km^2
    from scipy.spatial import distance_matrix
    dm = distance_matrix(xy, xy)
    np.fill_diagonal(dm, np.inf)
    spacing = float(np.min(dm, axis=1).mean() / cfg["rotor_diameter"])
    # principal axis of the layout
    c = xy - xy.mean(axis=0)
    w, v = np.linalg.eigh(c.T @ c)
    axis = np.degrees(np.arctan2(v[1, -1], v[0, -1])) % 180
    return {
        "n_turbines": int(cfg["n_turbines"]),
        "rated_mw": float(cfg["n_turbines"] * cfg["rated_power"] / 1000),
        "hub_height_m": float(cfg["hub_height"]),
        "rotor_m": float(cfg["rotor_diameter"]),
        "layout_area_km2": area,
        "spacing_d": spacing,
        "layout_axis_deg": float(axis),
    }


def circular_diff(a: float, b: float) -> float:
    d = abs(a - b) % 180
    return float(min(d, 180 - d))


def build() -> tuple[pd.DataFrame, dict]:
    cfg = yaml.safe_load((ROOT / "configs" / "turbine_params.yaml").read_text(encoding="utf-8"))
    wake = pd.read_csv(OUT / "_summary.csv").groupby("site").wake_loss_mean.mean()
    asset = pd.read_csv(ROOT / "data" / "external" / "lahauteborne" / "la-haute-borne_asset_table.csv")
    lat0, lon0 = asset.Latitude.mean(), asset.Longitude.mean()
    layout = []
    for r in asset.itertuples():
        layout.append({
            "id": r.Wind_turbine_name,
            "x": (r.Longitude - lon0) * 111320 * np.cos(np.deg2rad(lat0)),
            "y": (r.Latitude - lat0) * 111320,
        })
    sd = pd.read_csv(ROOT / "data" / "raw" / "sdwpf" / "sdwpf_turb_location_elevation.csv")
    hot = pd.read_csv(ROOT / "data" / "external" / "hill_of_towie_metadata.csv")
    lat0, lon0 = hot.Latitude.mean(), hot.Longitude.mean()
    cfg["hill_of_towie"] = {
        "name": "Hill of Towie", "n_turbines": len(hot), "rated_power": 2300,
        "hub_height": float(hot["Hub Height (m)"].mean()),
        "rotor_diameter": float(hot["Rotor Diameter (m)"].mean()),
        "latitude": float(lat0), "longitude": float(lon0),
        "layout": [{"id": r._2, "x": (r.Longitude - lon0) * 111320 * np.cos(np.deg2rad(lat0)),
                     "y": (r.Latitude - lat0) * 111320} for r in hot.itertuples()],
    }
    cfg["sdwpf"] = {
        "name": "SDWPF", "n_turbines": len(sd), "rated_power": 1500,
        "hub_height": 80.0, "rotor_diameter": 82.9,
        "latitude": None, "longitude": None,
        "layout": [{"id": int(r.TurbID), "x": float(r.x), "y": float(r.y),
                     "z": float(r.Ele)} for r in sd.itertuples()],
    }
    cfg["lahauteborne"] = {
        "name": "La Haute Borne", "n_turbines": len(layout), "rated_power": 2050,
        "hub_height": float(asset.Hub_height_m.mean()),
        "rotor_diameter": float(asset.Rotor_diameter_m.mean()),
        "latitude": float(lat0), "longitude": float(lon0), "layout": layout,
    }
    rows = {}
    for site, key in (("kelmarsh", "kelmarsh"), ("penmanshiel", "penmanshiel"),
                      ("lahauteborne", "lahauteborne"), ("sdwpf", "sdwpf"),
                      ("hill_of_towie", "hill_of_towie")):
        c = cfg[key]
        f = {"site": c["name"]}
        if c.get("latitude") is None:
            z = np.array([p["z"] for p in c["layout"]], float)
            f.update({"elev_mean_m": float(z.mean()), "elev_std_m": float(z.std()),
                      "elev_range_m": float(z.max() - z.min()),
                      "slope_mean_deg": np.nan, "tri_m": np.nan})
        else:
            f.update(terrain_grid(c["latitude"], c["longitude"]))
        if site == "lahauteborne":
            f.update(climate_features(
                site, path=ROOT / "data" / "cleaned" / "lahauteborne" / "lahauteborne_10min.parquet"))
        elif site == "hill_of_towie":
            f.update(climate_features(site, path=ROOT / "data" / "cleaned" / "hill_of_towie" / "hill_of_towie_10min.parquet"))
        elif site == "sdwpf":
            f.update(climate_features(
                site, path=ROOT / "data" / "cleaned" / "sdwpf" / "sdwpf_10min.parquet"))
        else:
            f.update(climate_features(site, cutoff=pd.Timestamp("2023-09-01", tz="UTC")))
        f.update(farm_features(c))
        f["wake_loss"] = float(wake[site]) if site in wake.index else np.nan
        rows[c["name"]] = f
    df = pd.DataFrame(rows).T
    geo = OUT / "geo_features.csv"
    if geo.exists():
        df = df.join(pd.read_csv(geo, index_col=0))
    return df, cfg


def _pair(df: pd.DataFrame, a: str, b: str) -> dict:
    groups = {
        "terrain": {
            "elev_mean_m": 500.0, "elev_std_m": 20.0, "elev_range_m": 50.0,
            "slope_mean_deg": 5.0, "tri_m": 20.0,
            "z0_m": 0.2, "coast_km": 20.0,
            "forest_frac": 0.3, "moor_frac": 0.3,
        },
        "climate": {
            "ws_mean": 1.0, "weibull_A": 1.0, "weibull_k": 0.5,
            "ti": 0.05, "shear_alpha": 0.05, "density_kgm3": 0.05,
            "diurnal_amp": 0.5, "seasonal_amp": 0.5,
            "ramp_q95": 0.5, "ramp_q99": 1.0,
            "ac1": 0.05, "ac6": 0.05, "ac144": 0.05, "psd_slope": 0.2,
        },
        "farm": {
            "n_turbines": 10.0, "rated_mw": 10.0, "hub_height_m": 20.0,
            "rotor_m": 20.0, "layout_area_km2": 2.0, "spacing_d": 1.0,
            "wake_loss": 0.05,
        },
        "power": {"cf": 0.1, "mean_power_kw": 2000.0},
    }
    weights = {"terrain": 0.25, "climate": 0.35, "farm": 0.20, "power": 0.20}
    rose_a = np.array(df.loc[a, "rose"], float)
    rose_b = np.array(df.loc[b, "rose"], float)
    m = 0.5 * (rose_a + rose_b)
    js = 0.5 * np.sum(rose_a * np.log((rose_a + 1e-12) / (m + 1e-12))) + \
        0.5 * np.sum(rose_b * np.log((rose_b + 1e-12) / (m + 1e-12)))
    axis_diff = circular_diff(float(df.loc[a, "layout_axis_deg"]),
                              float(df.loc[b, "layout_axis_deg"]))

    out, contrib = {}, {}
    for g, feats in groups.items():
        s, n = 0.0, 0
        for k, scale in feats.items():
            va, vb = float(df.loc[a, k]), float(df.loc[b, k])
            if np.isnan(va) or np.isnan(vb):
                continue
            s += ((va - vb) / scale) ** 2
            n += 1
        if g == "climate":
            s += (js / 0.5) ** 2
            n += 1
        if g == "farm":
            s += (axis_diff / 30.0) ** 2
            n += 1
        d = float(np.sqrt(s / max(n, 1)))
        out[g] = d
        contrib[g] = weights[g] * d ** 2
    out["wind_rose_js"] = float(js)
    out["layout_axis_diff_deg"] = axis_diff
    d = float(np.sqrt(sum(weights[g] * out[g] ** 2 for g in groups)))
    total = sum(contrib.values())
    contrib = {k: v / total for k, v in contrib.items()} if total else contrib
    return {"pair": [a, b], "group_distance": out, "weighted_contribution": contrib,
            "distance": d, "similarity": float(np.exp(-d))}


def similarity(df: pd.DataFrame) -> dict:
    from itertools import combinations
    return {"pairs": {f"{a} | {b}": _pair(df, a, b)
                      for a, b in combinations(df.index, 2)}}


if __name__ == "__main__":
    df, _ = build()
    df.to_csv(OUT / "farm_features.csv", encoding="utf-8-sig")
    sim = similarity(df)
    (OUT / "farm_similarity.json").write_text(json.dumps(sim, indent=1), encoding="utf-8")
    print(df.T.to_string())
    print(json.dumps(sim, indent=1))

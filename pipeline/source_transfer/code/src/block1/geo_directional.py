"""Directional geographic features: upwind sector roughness, horizon, coast exposure."""

from __future__ import annotations

import json
import math
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from shapely.geometry import Point, Polygon

ROOT = Path(__file__).resolve().parents[2]
GEO = ROOT / "data" / "geo"
OUT = ROOT / "data" / "physical"
RADII = [2000, 5000, 10000]
SECTORS = np.arange(0, 360, 30)


def coords() -> dict:
    cfg = yaml.safe_load((ROOT / "configs" / "turbine_params.yaml").read_text(encoding="utf-8"))
    hot = pd.read_csv(ROOT / "data" / "external" / "hill_of_towie_metadata.csv")
    return {
        "Kelmarsh": (cfg["kelmarsh"]["latitude"], cfg["kelmarsh"]["longitude"]),
        "Penmanshiel": (cfg["penmanshiel"]["latitude"], cfg["penmanshiel"]["longitude"]),
        "La Haute Borne": (48.4516, 5.5880),
        "Hill of Towie": (hot.Latitude.mean(), hot.Longitude.mean()),
    }


def project(lat, lon, lat0, lon0):
    return ((lon - lon0) * 111320 * math.cos(math.radians(lat0)),
            (lat - lat0) * 111320)


def sample_points(lat, lon):
    pts = []
    for sec in SECTORS:
        for r in RADII:
            br = math.radians(sec)
            dlat = (r * math.cos(br)) / 111320
            dlon = (r * math.sin(br)) / (111320 * math.cos(math.radians(lat)))
            pts.append((lat + dlat, lon + dlon))
    return pts


def elevations(pts):
    la = ",".join(f"{p[0]:.5f}" for p in pts)
    lo = ",".join(f"{p[1]:.5f}" for p in pts)
    u = f"https://api.open-meteo.com/v1/elevation?latitude={la}&longitude={lo}"
    return np.array(json.loads(urllib.request.urlopen(u, timeout=60).read())["elevation"], float)


def osm_polys(site: str):
    p = GEO / f"osm_{site}.json"
    if not p.exists():
        return []
    data = json.loads(p.read_text())
    polys = []
    for e in data.get("elements", []):
        g = e.get("geometry")
        if not g or len(g) < 3:
            continue
        tags = e.get("tags", {})
        lu, nat = tags.get("landuse", ""), tags.get("natural", "")
        if lu in ("farmland", "orchard", "vineyard"):
            z0 = 0.03
        elif lu == "forest" or nat == "wood":
            z0 = 0.5
        elif lu in ("grass", "meadow", "pasture"):
            z0 = 0.03
        elif lu in ("residential", "commercial", "industrial", "quarry"):
            z0 = 0.8
        elif lu in ("reservoir", "basin") or nat in ("water", "wetland"):
            z0 = 0.0002
        elif nat in ("heath", "moor", "scrub"):
            z0 = 0.1
        else:
            z0 = 0.1
        try:
            poly = Polygon([(q["lon"], q["lat"]) for q in g])
            if not poly.is_valid:
                poly = poly.buffer(0)
            polys.append((poly, z0))
        except Exception:
            continue
    return polys


def main():
    cfg = coords()
    rows = []
    for name, (lat, lon) in cfg.items():
        site = name.lower().replace(" ", "_")
        pts = sample_points(lat, lon)
        elev = elevations(pts)
        farm_elev = float(np.median(elev[:3]))
        polys = osm_polys(site)
        for i, sec in enumerate(SECTORS):
            zs, hs = [], []
            for j, r in enumerate(RADII):
                idx = i * len(RADII) + j
                e = elev[idx]
                zs.append(0.1)
                for poly, z0 in polys:
                    if poly.contains(Point(pts[idx][1], pts[idx][0])):
                        zs[-1] = z0
                        break
                hs.append(math.degrees(math.atan2(e - farm_elev, r)))
            rows.append(dict(farm=name, sector=int(sec), z0=float(np.mean(zs)),
                             horizon=float(max(hs)), elev_mean=float(np.mean(elev[i::12]))))
    d = pd.DataFrame(rows)
    d.to_csv(OUT / "geo_directional_sectors.csv", index=False)

    # target wind-rose weights from farm_features
    f = pd.read_csv(OUT / "farm_features.csv", index_col=0)
    pairs = []
    names = [n for n in cfg if n in f.index]
    for a in names:
        for b in names:
            if a == b:
                continue
            rose = np.array(json.loads(f.loc[b, "rose"].replace("'", '"')), float)
            wa = d[d.farm == a].sort_values("sector")
            wb = d[d.farm == b].sort_values("sector")
            dist = (np.abs(wa.z0.to_numpy() - wb.z0.to_numpy()) / 0.2 +
                    np.abs(wa.horizon.to_numpy() - wb.horizon.to_numpy()) / 5.0) / 2
            pairs.append(dict(source=a, target=b, d_geo=float(np.sum(rose * dist))))
    pd.DataFrame(pairs).to_csv(OUT / "geo_directional_pairs.csv", index=False)
    print(pd.DataFrame(pairs).round(3).to_string(index=False))


if __name__ == "__main__":
    main()

"""Geographic enrichment: OSM land use + Natural Earth coastline distance."""

from __future__ import annotations

import json
import math
import urllib.parse
import urllib.request
from pathlib import Path

import numpy as np
from shapely.geometry import LineString, MultiLineString, Point, Polygon
from shapely.ops import unary_union

ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / "data" / "geo"
CACHE.mkdir(parents=True, exist_ok=True)
OVERPASS = "https://overpass-api.de/api/interpreter"


def _project(lat, lon, lat0, lon0):
    return (lon - lon0) * 111320.0 * math.cos(math.radians(lat0)), (lat - lat0) * 111320.0


def osm_fractions(site: str, lat: float, lon: float, radius_m: float = 5000) -> dict:
    path = CACHE / f"osm_{site}.json"
    if path.exists():
        data = json.loads(path.read_text())
    else:
        q = (f'[out:json][timeout:120];('
             f'way["landuse"](around:{int(radius_m)},{lat},{lon});'
             f'way["natural"](around:{int(radius_m)},{lat},{lon});'
             f');out tags geom;')
        req = urllib.request.Request(
            OVERPASS, data=urllib.parse.urlencode({"data": q}).encode(),
            headers={"User-Agent": "wind-agent/1.0"})
        raw = urllib.request.urlopen(req, timeout=180).read()
        if not raw.lstrip().startswith(b"{"):
            raise RuntimeError(f"overpass non-json response: {raw[:200]!r}")
        data = json.loads(raw)
        path.write_text(json.dumps(data))

    circle = Point(0, 0).buffer(radius_m, resolution=64)
    areas = {"farmland": 0.0, "forest": 0.0, "grass": 0.0, "urban": 0.0,
             "water": 0.0, "moor": 0.0, "other": 0.0}
    for e in data.get("elements", []):
        geom = e.get("geometry")
        if not geom or len(geom) < 3:
            continue
        pts = [_project(p["lat"], p["lon"], lat, lon) for p in geom]
        try:
            poly = Polygon(pts)
            if not poly.is_valid:
                poly = poly.buffer(0)
            inter = poly.intersection(circle)
            if inter.is_empty:
                continue
            a = inter.area
        except Exception:
            continue
        tags = e.get("tags", {})
        lu = tags.get("landuse", "")
        nat = tags.get("natural", "")
        key = "other"
        if lu == "farmland" or lu == "orchard" or lu == "vineyard":
            key = "farmland"
        elif lu == "forest" or nat == "wood":
            key = "forest"
        elif lu in ("grass", "meadow", "pasture"):
            key = "grass"
        elif lu in ("residential", "commercial", "industrial", "quarry"):
            key = "urban"
        elif lu in ("reservoir", "basin") or nat in ("water", "wetland"):
            key = "water"
        elif nat in ("heath", "moor", "scrub"):
            key = "moor"
        areas[key] += a
    total = sum(areas.values()) or 1.0
    frac = {k: v / total for k, v in areas.items()}
    # simple roughness lookup (m)
    z0 = (0.0002 * frac["water"] + 0.03 * frac["farmland"] + 0.03 * frac["grass"]
          + 0.5 * frac["forest"] + 0.8 * frac["urban"] + 0.1 * frac["moor"]
          + 0.1 * frac["other"])
    return {**{f"{k}_frac": v for k, v in frac.items()}, "z0_m": z0}


def coast_distance_km(lat: float, lon: float) -> float:
    path = CACHE / "ne_10m_coastline.geojson"
    if not path.exists():
        url = ("https://raw.githubusercontent.com/nvkelso/natural-earth-vector/"
               "master/geojson/ne_10m_coastline.geojson")
        path.write_bytes(urllib.request.urlopen(url, timeout=120).read())
    data = json.loads(path.read_text())
    lines = []
    for f in data["features"]:
        g = f["geometry"]
        coords = g["coordinates"]
        if g["type"] == "LineString":
            coords = [coords]
        for line in coords:
            pts = [_project(p[1], p[0], lat, lon) for p in line]
            lines.append(LineString(pts))
    nearest = unary_union(lines).distance(Point(0, 0))
    return float(nearest / 1000.0)

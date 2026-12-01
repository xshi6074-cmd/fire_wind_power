"""Dataset builder for the single-point GEFS adaptation.

Reuses fm_finetune.data (WindowMaker, SCADA columns, GEFS issue/run loading and
the +7h availability rule) so windows, labels, masks and the NWP prior are
identical to the FM protocol. Normalization statistics come from the training
split only. Turbine coordinates come from the real WT_static.csv files.
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

CODE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(CODE_DIR))
from fm_finetune import configs as C  # noqa: E402
from fm_finetune.data import (STATIC, STEP_NS, WindowMaker,  # noqa: E402
                              load_common_keys, load_run)

DATA_ROOT = Path(os.environ.get("KP_DATA_ROOT", "/data2/zian/kp_data"))
HIST = 288
FUT = 144
WEATHER_VARS = ["wind_u_80m", "wind_v_80m", "temperature_80m", "pressure_80m"]

ALL_TURBINES = [t for farm in STATIC for t in STATIC[farm]["turbines"]]
SITE_ID = {t: i for i, t in enumerate(ALL_TURBINES)}


def target_order(farm, target):
    """Station axis order: target first, then the real neighbors (no target dup)."""
    turbines = STATIC[farm]["turbines"]
    i = turbines.index(target)
    return [i] + [j for j in range(len(turbines)) if j != i]


def ensure_target_first(rec):
    """Reorder the station axis of an old-cache record so the target is first.

    Records built after the fix carry target_first=True and pass through."""
    if rec.get("target_first"):
        return rec
    order = target_order(rec["farm"], rec["turbine"])
    rec = dict(rec)
    rec["x"] = rec["x"][:, order]
    rec["geometry"] = rec["geometry"][order]
    rec["ids"] = rec["ids"][order]
    rec["target_first"] = True
    return rec


def turbine_coords():
    """Real lat/lon per turbine from WT_static.csv."""
    out = {}
    for farm, path in [("Kelmarsh", DATA_ROOT / "raw/Kelmarsh/Kelmarsh_WT_static.csv"),
                       ("Penmanshiel", DATA_ROOT / "raw/Penmanshiel/Penmanshiel_WT_static.csv")]:
        df = pd.read_csv(path, encoding="utf-8-sig")
        for i, t in enumerate(STATIC[farm]["turbines"]):
            row = df.iloc[i]
            out[t] = (float(row["Latitude"]), float(row["Longitude"]))
    return out


def geometry_matrix(farm, target, coords):
    """(dx_km, dy_km, dist_km)/10km per station; station 0 is the target."""
    lat0, lon0 = coords[target]
    rows = []
    for t in STATIC[farm]["turbines"]:
        lat, lon = coords[t]
        dy = (lat - lat0) * 111.32
        dx = (lon - lon0) * 111.32 * np.cos(np.deg2rad(lat0))
        dist = float(np.hypot(dx, dy))
        rows.append([dx / 10.0, dy / 10.0, dist / 10.0])
    return np.asarray(rows, dtype=np.float32)


def calendar_features(times_ns):
    t = pd.to_datetime(times_ns)
    hour = t.hour + t.minute / 60.0
    doy = t.dayofyear + hour / 24.0
    return np.stack([np.sin(2 * np.pi * hour / 24), np.cos(2 * np.pi * hour / 24),
                     np.sin(2 * np.pi * doy / 365.25), np.cos(2 * np.pi * doy / 365.25)],
                    axis=-1).astype(np.float32)


def weather_for_origin(maker, farm, origin_ns):
    """Future 144-step single-point weather: ensemble-mean 4 vars at 10min.

    Returns (values[144,4] raw, missing[144,4] bool, prior[144] or None).
    prior is None when the origin has no usable run (same rule as FM)."""
    bundle = maker.nwp_for_origin(farm, origin_ns)
    init = maker.issue(farm).get(int(origin_ns))
    if init is None:
        return None, None, None
    df = load_run(farm, init).copy()
    df["lead_time"] = pd.to_timedelta(df["lead_time"])
    lo = origin_ns + STEP_NS - init
    values, missing = [], []
    for var in WEATHER_VARS:
        piv = df.pivot_table(index="lead_time", columns="ensemble_member", values=var)
        grid = pd.timedelta_range(piv.index.min(), piv.index.max(), freq="10min")
        piv = piv.reindex(grid).interpolate(method="time", limit_direction="both")
        series = piv.mean(axis=1).to_numpy(dtype=np.float64)
        idx0 = int((lo - int(piv.index.min() / pd.Timedelta("1ns"))) // STEP_NS)
        seg = series[idx0:idx0 + FUT] if 0 <= idx0 and idx0 + FUT <= len(series) else None
        if seg is None or not np.isfinite(seg).all():
            values.append(np.zeros(FUT))
            missing.append(np.ones(FUT, dtype=bool))
        else:
            values.append(seg)
            missing.append(np.zeros(FUT, dtype=bool))
    prior = bundle["future"] if bundle is not None else None
    return np.stack(values, axis=-1), np.stack(missing, axis=-1), prior


def station_history(maker, farm, target, hist_start_ns):
    """x[288,S,3]: standardized-later wind, missing flag, age/288 (real gaps)."""
    times = hist_start_ns + np.arange(HIST) * STEP_NS
    cols = []
    for t in STATIC[farm]["turbines"]:
        sc = maker.scada(t)
        i0 = int((hist_start_ns - sc["ns"][0]) // STEP_NS)
        wind = sc["wind"][i0:i0 + HIST]
        valid = sc["wind_valid"][i0:i0 + HIST].astype(bool)
        age = np.zeros(HIST)
        run = 0
        for k in range(HIST):
            run = 0 if valid[k] else min(run + 1, HIST)
            age[k] = run
        cols.append(np.stack([np.where(valid, wind, np.nan),
                              ~valid, age / HIST], axis=-1))
    return np.stack(cols, axis=1).astype(np.float32), times


def build_split(run_dir, split, out_path, limit=None, keys_out=None):
    maker = WindowMaker("W_DIRECT", C.SHARED["history_points"], C.SHARED["future_points"])
    keys = load_common_keys(run_dir, C.SHARED, split)
    if limit:
        keys = keys[:limit]
    coords = turbine_coords()
    records = []
    for n, (farm, turbine, origin) in enumerate(keys):
        rec, reason = maker.make_window(farm, turbine, origin)
        if rec is None:
            raise RuntimeError(f"manifest window failed to build: {farm} {turbine} {origin}: {reason}")
        origin_ns = int(pd.Timestamp(origin).value)
        hist_start_ns = origin_ns - (HIST - 1) * STEP_NS
        x, hist_times = station_history(maker, farm, turbine, hist_start_ns)
        weather, wmissing, prior = weather_for_origin(maker, farm, origin_ns)
        if prior is None:
            weather = np.zeros((FUT, 4)); wmissing = np.ones((FUT, 4), dtype=bool)
            prior = np.zeros(FUT)
        fut_times = origin_ns + (1 + np.arange(FUT)) * STEP_NS
        order = target_order(farm, turbine)
        records.append({
            "farm": farm, "turbine": turbine, "origin": str(origin),
            "target_first": True,
            "x": x[:, order], "weather": np.concatenate(
                [weather, wmissing.astype(np.float32)], axis=-1).astype(np.float32),
            "geometry": geometry_matrix(farm, turbine, coords)[order],
            "past_time": calendar_features(hist_times),
            "future_time": calendar_features(fut_times),
            "ids": np.array([SITE_ID[STATIC[farm]["turbines"][j]] for j in order],
                            dtype=np.int64),
            "grid_prior": prior.astype(np.float32),
            "y": rec["label"].astype(np.float32),
            "mask": rec["label_mask"].astype(bool),
        })
        if (n + 1) % 5000 == 0:
            print(f"built {n + 1}/{len(keys)}", flush=True)
    np.savez(out_path, records=np.array(records, dtype=object), allow_pickle=True)
    if keys_out:
        keys_out.write_text(json.dumps(
            [{"farm": r["farm"], "turbine": r["turbine"], "origin": r["origin"]}
             for r in records]))
    return len(records)


def compute_stats(train_path, out_path):
    """Normalization stats from the training split only."""
    records = np.load(train_path, allow_pickle=True)["records"]
    wind, weather = [], []
    for r in records:
        v = r["x"][:, :, 0]
        wind.append(v[np.isfinite(v)])
        w = r["weather"][:, :4]
        m = r["weather"][:, 4:] < 0.5
        weather.append(np.where(m, w, np.nan))
    wind = np.concatenate(wind)
    weather = np.concatenate(weather)
    wmean = np.nanmean(weather, axis=0)
    wstd = np.nanstd(weather, axis=0)
    wstd = np.where(wstd > 1e-6, wstd, 1.0)
    stats = {"wind_mean": float(wind.mean()), "wind_std": float(wind.std()),
             "weather_mean": wmean.tolist(),
             "weather_std": wstd.tolist()}
    out_path.write_text(json.dumps(stats, indent=1))
    return stats

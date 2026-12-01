"""Shared constants, config loading, and data access for the base-fit stage."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
FARMS = ("Kelmarsh", "Penmanshiel")


def load_config(path: str | Path | None = None) -> dict:
    cfg_path = Path(path) if path else HERE / "config.json"
    with open(cfg_path, encoding="utf-8") as fh:
        cfg = json.load(fh)
    cfg["_config_path"] = str(cfg_path)
    return cfg


def md5_of(path: str | Path, chunk: int = 1 << 22) -> str:
    h = hashlib.md5()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def data_root(cfg: dict) -> Path:
    return Path(cfg["data_root"])


def run_root(cfg: dict) -> Path:
    root = Path(cfg["run_root"])
    root.mkdir(parents=True, exist_ok=True)
    return root


def stage_dir(cfg: dict, *parts: str) -> Path:
    out = run_root(cfg).joinpath(*parts)
    out.mkdir(parents=True, exist_ok=True)
    return out


def load_statics(cfg: dict) -> pd.DataFrame:
    """Turbine static parameters from the publisher static tables (fixed versions)."""
    rows = []
    for farm in FARMS:
        table = pd.read_csv(data_root(cfg) / "raw" / farm / f"{farm}_WT_static.csv",
                            encoding="utf-8-sig")
        table = table.dropna(subset=["Title"])
        for _, rec in table.iterrows():
            number = int(str(rec["Title"]).split()[-1])
            rows.append({
                "farm": farm,
                "turbine": f"{farm}_{number:02d}",
                "rated_power_kw": float(rec["Rated power (kW)"]),
                "hub_height_m": float(rec["Hub Height (m)"]),
                "rotor_diameter_m": float(rec["Rotor Diameter (m)"]),
                "model": str(rec["Model"]),
                "latitude": float(rec["Latitude"]),
                "longitude": float(rec["Longitude"]),
            })
    statics = pd.DataFrame(rows)
    expected = {"Kelmarsh": 6, "Penmanshiel": 14}
    for farm, n in expected.items():
        assert (statics.farm == farm).sum() == n, f"unexpected turbine count for {farm}"
    assert "Penmanshiel_03" not in set(statics.turbine), "publisher notes no WT03"
    return statics


def load_issues(cfg: dict, farm: str) -> pd.DataFrame:
    issues = pd.read_parquet(data_root(cfg) / "gefs" / f"{farm}_issue_runs.parquet")
    return issues.sort_values("issue_time").reset_index(drop=True)


def load_scada(cfg: dict, turbine: str) -> pd.DataFrame:
    frame = pd.read_parquet(data_root(cfg) / "scada_keepfirst" / f"{turbine}.parquet")
    return frame[["wind_speed_ms", "power_kw"]]


def origin_grid(cfg: dict) -> pd.DatetimeIndex:
    start = pd.Timestamp(cfg["origins_start"], tz="UTC")
    stop = pd.Timestamp(cfg["origins_stop_exclusive"], tz="UTC")
    return pd.date_range(start, stop, freq=f"{cfg['origin_freq_hours']}h",
                         inclusive="left", tz="UTC")


def partition_bounds(cfg: dict) -> dict:
    return {name: (pd.Timestamp(lo, tz="UTC"), pd.Timestamp(hi, tz="UTC"))
            for name, (lo, hi) in cfg["partitions"].items()}


def window_partition(cfg: dict, origin: pd.Timestamp) -> str | None:
    """Partition of a full 24h label window (origin, origin+24h]; None if it crosses.

    Labels are origin+step .. origin+horizon (inclusive). A window belongs to a
    partition [lo, hi) only if every label lies inside it, so the window's last
    label must be strictly before hi; a window ending exactly at hi crosses.
    """
    horizon = pd.Timedelta(hours=cfg["horizon_hours"])
    step = pd.Timedelta(minutes=cfg["step_minutes"])
    for name, (lo, hi) in partition_bounds(cfg).items():
        if origin + step >= lo and origin + horizon < hi:
            return name
    return None


def label_window_check(cfg: dict, origin: pd.Timestamp, partition: str) -> bool:
    return window_partition(cfg, origin) == partition


def lead_bins(cfg: dict) -> list[tuple[float, float]]:
    return [(float(lo), float(hi)) for lo, hi in cfg["lead_bins_h"]]


def lead_bin_label(cfg: dict, lead_hours: float) -> str:
    for lo, hi in lead_bins(cfg):
        if lo < lead_hours <= hi:
            return f"({lo:g},{hi:g}]"
    return "out_of_range"

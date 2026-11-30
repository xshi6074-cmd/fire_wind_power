"""Shared time contract for the GEFS 144-point experiments (no model imports)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

REVISION = "timefix1"
STEP = pd.Timedelta(minutes=10)
HORIZON = pd.Timedelta(hours=24)
PARTITIONS = {
    "train": (pd.Timestamp("2023-01-01"), pd.Timestamp("2023-08-15")),
    "stop": (pd.Timestamp("2023-08-15"), pd.Timestamp("2023-09-01")),
    "val": (pd.Timestamp("2023-09-01"), pd.Timestamp("2023-11-01")),
    "test": (pd.Timestamp("2023-11-01"), pd.Timestamp("2024-01-01")),
}
KEY = ["farm", "turbine", "origin", "valid_time"]


def window_mask(origins, partition: str) -> np.ndarray:
    """Keep complete 24h forecasts in [start, end); even lead 144 must be < end.

    Applies to sparse-lead training too: partition by the full task horizon,
    not by the last sampled training lead. History may precede the partition.
    """
    times = pd.DatetimeIndex(origins)
    start, end = PARTITIONS[partition]
    if times.tz is not None:
        times = times.tz_convert("UTC").tz_localize(None)
    return np.asarray((times >= start) & (times + HORIZON < end))


def partition_rows(rows: pd.DataFrame, partition: str) -> pd.DataFrame:
    out = rows.loc[window_mask(rows.origin, partition)].copy()
    if not out.empty:
        start, end = PARTITIONS[partition]
        if not ((out.valid_time >= start) & (out.valid_time < end)).all():
            raise ValueError(f"{partition}: target timestamp outside partition")
    return out


def prediction_origins(hours, partition: str) -> pd.DatetimeIndex:
    hours = pd.DatetimeIndex(hours)
    return hours[window_mask(hours, partition)]


def causal_history(arr, positions, npts: int, delay_minutes: int = 10) -> np.ndarray:
    """Average only records whose timestamp + assumed delay <= origin.

    The default +10min is an explicit conservative assumption, NOT confirmation
    of the SCADA publisher's interval semantics. Labels retain raw timestamps.
    """
    if delay_minutes < 0 or delay_minutes % 10:
        raise ValueError("SCADA delay must be a nonnegative multiple of 10 minutes")
    positions = np.asarray(positions, dtype=int) - delay_minutes // 10
    out = np.full(len(positions), np.nan, dtype=np.float32)
    for i, pos in enumerate(positions):
        if pos - npts + 1 >= 0 and pos < len(arr):
            values = np.asarray(arr[pos - npts + 1:pos + 1], dtype=float)
            finite = values[np.isfinite(values)]
            if finite.size:
                out[i] = finite.mean()
    return out


def add_contract_args(parser) -> None:
    parser.add_argument("--scada-delay-minutes", type=int, default=10,
                        help="Assumed record availability lag (default 10; not publisher-verified)")
    parser.add_argument("--gefs-delay-hours", type=int, default=7,
                        help="Assumed 00Z forecast availability lag (default 7)")


def run_tag(args) -> str:
    if args.scada_delay_minutes < 0 or args.scada_delay_minutes % 10:
        raise ValueError("SCADA delay must be a nonnegative multiple of 10 minutes")
    if not 0 <= args.gefs_delay_hours < 24:
        raise ValueError("GEFS delay must be in [0, 24) hours")
    tag = f"{REVISION}_g{args.gefs_delay_hours}_s{args.scada_delay_minutes}"
    if hasattr(args, "pooled"):
        tag += "_pooled" if args.pooled else "_per_farm"
    if getattr(args, "tune", False):
        tag += "_tuned"
    return tag


def validate_predictions(frame: pd.DataFrame, partition: str) -> dict:
    """Reject duplicate keys/partial horizons; count failures separately from labels."""
    if frame.empty:
        raise ValueError("No prediction rows")
    keys = ["target", "method"] + KEY
    if frame[keys].isna().any().any() or frame.duplicated(keys).any():
        raise ValueError("Missing or duplicate prediction keys")
    if not window_mask(frame.origin, partition).all():
        raise ValueError("Prediction horizon crosses partition boundary")
    leads = (frame.valid_time - frame.origin) / STEP
    if not (leads.between(1, 144) & (leads == np.floor(leads))).all():
        raise ValueError("Targets must be steps 1..144 on the 10-minute grid")
    if not np.allclose(frame.lead_hours, leads / 6, rtol=0, atol=1e-10):
        raise ValueError("lead_hours and valid_time disagree")
    counts = frame.groupby(["target", "method", "farm", "turbine", "origin"]).size()
    if not counts.eq(144).all():
        raise ValueError("Every emitted forecast must contain all 144 rows (including missing labels)")
    labels = np.isfinite(frame.obs.to_numpy())
    if not np.array_equal(frame.label_valid.to_numpy(dtype=bool), labels):
        raise ValueError("label_valid must depend on observations, not predictions")
    if np.isinf(frame.pred.to_numpy()).any():
        raise ValueError("Infinite predictions must be recorded as failed/NaN")
    valid_pred = np.isfinite(frame.pred.to_numpy())
    return {"rows": len(frame), "valid_labels": int(labels.sum()),
            "valid_predictions": int(valid_pred.sum()),
            "failed_predictions_on_valid_labels": int((labels & ~valid_pred).sum()),
            "prediction_failure_rate_on_valid_labels":
                float((labels & ~valid_pred).sum() / labels.sum()) if labels.any() else None}


def validate_comparison(frame: pd.DataFrame, partition: str) -> None:
    """Paired scoring requires identical keys, observations, label masks and ratings."""
    validate_predictions(frame, partition)
    for _, target in frame.groupby("target"):
        groups = list(target.groupby("method"))
        if len(groups) < 2:
            raise ValueError("A comparison requires at least two methods per target")
        reference = groups[0][1].set_index(KEY).sort_index()
        for method, group in groups[1:]:
            candidate = group.set_index(KEY).sort_index()
            if not reference.index.equals(candidate.index):
                raise ValueError(f"{method}: different forecast keys; select a declared common cohort first")
            for column in ("obs", "rated_power_kw", "label_valid"):
                if not np.array_equal(reference[column].to_numpy(), candidate[column].to_numpy(),
                                      equal_nan=True):
                    raise ValueError(f"{method}: inconsistent {column}")


def save_contract(directory: Path, args, script: str, rows: pd.DataFrame,
                  predictions: pd.DataFrame) -> None:
    audit = validate_predictions(predictions, args.period)
    files = [Path(script), Path(__file__)]
    manifest = {
        "revision": REVISION, "run_tag": run_tag(args), "period": args.period,
        "arguments": vars(args), "timezone": "UTC", "horizon_points": 144,
        "step_minutes": 10, "partition_intervals": "[start,end), origin+24h < end",
        "partitions": {k: [str(a), str(b)] for k, (a, b) in PARTITIONS.items()},
        "train_rows": len(partition_rows(rows, "train")),
        "early_stop_rows": len(partition_rows(rows, "stop")),
        "scada_availability": "raw timestamp + configured delay <= origin",
        "scada_timestamp_semantics": "unverified; labels use raw observation timestamps",
        "gefs_availability": "00Z initialisation + configured delay; assumption, not verified delivery log",
        "test_status": "2023-11/12 previously evaluated by v1/v3; not project-wide untouched holdout",
        "source_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
        "prediction_audit": audit,
        "aggregation": "per-turbine MAE/RMSE (kW), nRMSE/rating, equal turbine weight within farm",
    }
    (directory / "run_contract.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")

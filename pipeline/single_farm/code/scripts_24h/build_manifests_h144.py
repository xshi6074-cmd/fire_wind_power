"""Build H=144 manifests for the 24h extension (2026-12-01).

- Cold-start D7/14/30/90 x H144: same builder/purge rule as the existing
  cold-start grid (train label span 144 points purged before the selection
  tail), written to the NEW run root (old H6/H24 manifests untouched).
- FULL segment (original non-cold-start training range): hourly origins
  Mar 1 - Aug 31 2023 (same grid family as the original FM training),
  72h history warmup, train labels must end before the selection tail
  (last 24h of usable origins, 256 windows seed 42); report set Sep-Oct
  never used for selection; Nov-Dec untouched.
Also reports per-cell train/select counts (insufficient-sample cells are
flagged, not silently trained).
"""
import os
import json
import random
import sys
from pathlib import Path

import pandas as pd

CODE_DIR = Path(os.environ.get("KP_CODE_DIR",
    Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(CODE_DIR))
from fm_finetune import configs as C  # noqa: E402
from fm_finetune.data import STATIC, WindowMaker  # noqa: E402
from coldstart.manifest import (N_SELECT, SEED, SELECT_HOURS,  # noqa: E402
                                _hash_keys, build_d_keys)

import os
RUN24 = Path(os.environ.get(
    "KP_COLD_RUN_ROOT",
    "/data2/zian/kp_runs/coldstart-24h-20261201"))
H = 144
report = {}

# cold-start cells: H6/H24 (1h/4h paired grid) + H144 (24h mainline)
for D in (7, 14, 30, 90):
    for Hh in (6, 24, 144):
        out = RUN24 / "manifests" / f"D{D}_H{Hh}"
        if (out / "train_keys.json").exists():
            continue
        meta = build_d_keys(D, Hh, out)
        report[f"D{D}_H{Hh}"] = {"n_train": meta["n_train"],
                                 "n_select": meta["n_select"]}
        print(f"D{D}_H{Hh}: train={meta['n_train']}", flush=True)

# FULL segment
# canonical name matches consumers f"D{D}_H{H}" with D="FULL"
out = RUN24 / "manifests" / "DFULL_H144"
out.mkdir(parents=True, exist_ok=True)
VAL_START = pd.Timestamp("2023-09-01 00:00", tz="UTC")
TRAIN_START = pd.Timestamp(C.SHARED["train_origins"][0], tz="UTC")
lo = TRAIN_START + pd.Timedelta(minutes=10 * C.SHARED["history_points"])
hi = VAL_START - pd.Timedelta(minutes=10 * H)
select_from = hi - pd.Timedelta(hours=SELECT_HOURS)
train_hi = select_from - pd.Timedelta(minutes=10 * H)
maker = WindowMaker("W_NWP_ERROR", C.SHARED["history_points"],
                    C.SHARED["future_points"])
grid = pd.date_range(lo, hi, freq="1h")  # original hourly training grid
train_keys, select_pool = [], []
for farm in STATIC:
    for turbine in STATIC[farm]["turbines"]:
        for origin in grid:
            rec, _ = maker.make_window(farm, turbine, origin)
            if rec is None:
                continue
            key = {"farm": farm, "turbine": turbine, "origin": str(origin)}
            if origin >= select_from:
                select_pool.append(key)
            elif origin <= train_hi:
                train_keys.append(key)
rng = random.Random(SEED)
rng.shuffle(select_pool)
select_keys = select_pool[:N_SELECT]
meta = {"segment": "FULL (original non-cold-start training range)",
        "train_origins_cfg": list(C.SHARED["train_origins"]),
        "origin_lo": str(lo), "origin_hi": str(hi),
        "select_from": str(select_from), "train_hi": str(train_hi),
        "purge_rule": "train label segment (origin, origin+144] ends <= "
                      "select_from",
        "grid": "1h (original FM training grid)",
        "n_train": len(train_keys), "n_select_pool": len(select_pool),
        "n_select": len(select_keys), "seed": SEED,
        "train_keys_hash": _hash_keys(train_keys),
        "select_keys_hash": _hash_keys(select_keys)}
(out / "train_keys.json").write_text(json.dumps(train_keys))
(out / "select_keys.json").write_text(json.dumps(select_keys))
(out / "manifest.json").write_text(json.dumps(meta, indent=1))
report["FULL_H144"] = {"n_train": len(train_keys),
                       "n_select": len(select_keys),
                       "train_hi": str(train_hi)}
print(f"FULL_H144: train={len(train_keys)} select={len(select_keys)}",
      flush=True)

(RUN24 / "manifests" / "build_report.json").write_text(
    json.dumps(report, indent=1))
print(json.dumps(report, indent=1))

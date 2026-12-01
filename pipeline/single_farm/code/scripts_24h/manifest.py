"""Cold-start D-window manifests.

Usable origins: history warm-up (432 pts = 72h) and the training future H
must both lie inside the D calendar days before the fixed validation start
2023-09-01 00Z. Nothing outside D may be learned from labels; the manifest
is the only source of sample membership. Selection subset = fixed 256 windows
sampled (seed 42) from the last 24h of usable origins, shared by all models
in the (D,H) cell; report set (Sep-Oct) is never used for selection.
"""
import json
import random
import sys
from pathlib import Path

import pandas as pd

CODE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(CODE_DIR))
from fm_finetune import configs as C  # noqa: E402
from fm_finetune.data import STATIC, STEP_NS, WindowMaker  # noqa: E402

VAL_START = pd.Timestamp("2023-09-01 00:00", tz="UTC")
WARM_POINTS = C.SHARED["history_points"]  # 432 = 72h
SELECT_HOURS = 24
N_SELECT = 256
SEED = 42


def origin_bounds(D_days, H_points):
    d_start = VAL_START - pd.Timedelta(days=D_days)
    lo = d_start + pd.Timedelta(minutes=10 * WARM_POINTS)
    hi = VAL_START - pd.Timedelta(minutes=10 * H_points)
    return d_start, lo, hi


def build_d_keys(D_days, H_points, out_dir):
    """Keys per (D,H): dict with train/select lists of {farm,turbine,origin}."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    d_start, lo, hi = origin_bounds(D_days, H_points)
    maker = WindowMaker("W_NWP_ERROR", WARM_POINTS, C.SHARED["future_points"])
    grid = pd.date_range(lo, hi, freq="10min")
    select_from = hi - pd.Timedelta(hours=SELECT_HOURS)
    # label-interval purge: a train origin's label segment (origin, origin+H]
    # must end no later than the first selection origin, so training labels
    # never overlap the selection label segment
    train_hi = select_from - pd.Timedelta(minutes=10 * H_points)
    train_keys, select_pool = [], []
    missing_turbines = set()
    for farm in STATIC:
        for turbine in STATIC[farm]["turbines"]:
            for origin in grid:
                try:
                    rec, _ = maker.make_window(farm, turbine, origin)
                except FileNotFoundError:
                    missing_turbines.add(turbine)
                    continue
                if rec is None:
                    continue
                key = {"farm": farm, "turbine": turbine,
                       "origin": str(origin)}
                if origin >= select_from:
                    select_pool.append(key)
                elif origin <= train_hi:
                    train_keys.append(key)
    rng = random.Random(SEED)
    rng.shuffle(select_pool)
    select_keys = select_pool[:N_SELECT]
    meta = {"missing_turbines": sorted(missing_turbines),
            "D_days": D_days, "H_points": H_points,
            "d_start": str(d_start), "origin_lo": str(lo), "origin_hi": str(hi),
            "select_from": str(select_from), "train_hi": str(train_hi),
            "purge_rule": "train label segment (origin, origin+H] ends <= select_from",
            "n_train": len(train_keys),
            "n_select_pool": len(select_pool), "n_select": len(select_keys),
            "seed": SEED,
            "train_keys_hash": _hash_keys(train_keys),
            "select_keys_hash": _hash_keys(select_keys)}
    (out_dir / "train_keys.json").write_text(json.dumps(train_keys))
    (out_dir / "select_keys.json").write_text(json.dumps(select_keys))
    (out_dir / "manifest.json").write_text(json.dumps(meta, indent=1))
    return meta


def _hash_keys(keys):
    import hashlib
    h = hashlib.sha256()
    for k in keys:
        h.update(f"{k['farm']}|{k['turbine']}|{k['origin']}\n".encode())
    return h.hexdigest()


def load_keys(d_dir, kind):
    return json.loads((Path(d_dir) / f"{kind}_keys.json").read_text())


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--D", type=int, required=True)
    ap.add_argument("--H", type=int, required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    print(json.dumps(build_d_keys(args.D, args.H, args.out), indent=1))

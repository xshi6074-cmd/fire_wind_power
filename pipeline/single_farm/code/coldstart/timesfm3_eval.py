"""TimesFM3 report-set evaluation (fixed restore alignment), 2026-11-29 r2.

This module is the eval entry for all timesfm3 cells. It replaces
timesfm3_adapter.eval_cell, whose restore addition broadcast H-point
predictions against the full 144-point restore array
(ValueError: (6,) vs (144,)); the bug was eval-only, training and all saved
checkpoints are unaffected and keep their identity
(timesfm3_adapter.py sha256 a4b1076d2b171492f0ba95e660b6a81b4eb77eb289cc93b
fe7d7e5137c352cdf).

Fix: restore/labels/mask are all sliced to the same lead window lead_idx < H
(restore[:H]; labels/mask come from the FM original parquet filtered to
lead_idx < H and merged one_to_one on farm/turbine/origin/lead_idx).
Prediction model, checkpoint, and window construction are unchanged.
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

CODE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(CODE_DIR))
from fm_finetune import configs as C  # noqa: E402
from fm_finetune.data import WindowMaker, load_common_keys  # noqa: E402
from fm_finetune.evaluate import score  # noqa: E402
from coldstart.timesfm3_adapter import (BLOCK, BUDGET_ID, FM_POINTS, FM_RUN_DIR,  # noqa: E402
                                        KEYS4, RUN_ROOT, load_tf3,
                                        predict_median)


def eval_cell(arm, D, H, adapter=False, device="cuda"):
    from coldstart.arm_blocks import run_tag
    wind_arm = os.environ.get("KP_WIND_ARM") or None
    cleaning = os.environ.get("KP_CLEANING") or "original"

    cell = f"D{D}_H{H}"
    cfg_id = f"{BLOCK}__timesfm3__{arm}__{cell}__{BUDGET_ID}" if adapter else \
        f"frozen__{BLOCK}__timesfm3__{cell}"
    from coldstart.arm_blocks import make_window_maker, run_tag
    wind_arm = os.environ.get("KP_WIND_ARM") or None
    cleaning = os.environ.get("KP_CLEANING") or "original"
    cfg_id = cfg_id + run_tag(wind_arm, cleaning)
    out_dir = RUN_ROOT / "eval" / cfg_id
    out_dir.mkdir(parents=True, exist_ok=True)

    _, model, _ = load_tf3(device)
    if adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(
            model, RUN_ROOT / "runs" /
            (f"{BLOCK}__timesfm3__{arm}__{cell}__{BUDGET_ID}"
             + run_tag(wind_arm, cleaning)) / "best_adapter")
    model.eval()

    maker = make_window_maker(wind_arm, cleaning, stage="report")
    keys = load_common_keys(FM_RUN_DIR, C.SHARED, "val")
    windows, failures = [], []
    for farm, turbine, origin in keys:
        rec, _ = maker.make_window(farm, turbine, pd.Timestamp(origin))
        if rec is None:
            failures.append((farm, turbine, str(origin)))
        else:
            windows.append(rec)
    preds = predict_median(model, [w["hist"] for w in windows], H, device)

    rows = []
    for w, p in zip(windows, preds):
        restore = np.asarray(w["restore"], dtype=np.float64)
        if len(p) != H or len(restore) < H:
            raise RuntimeError(f"shape drift: pred {len(p)} restore "
                               f"{len(restore)} H {H}")
        restored = np.asarray(p, dtype=np.float64) + restore[:H]
        for j in range(H):
            rows.append({"farm": w["farm"], "turbine": w["turbine"],
                         "origin": pd.Timestamp(w["origin"]), "lead_idx": j,
                         "pred": float(restored[j])})
    df = pd.DataFrame(rows)
    df.to_parquet(out_dir / "points_val.parquet", index=False)

    ref = pd.read_parquet(FM_POINTS, columns=KEYS4 + ["label", "mask"])
    ref = ref[ref["lead_idx"] < H]
    ref["origin"] = pd.to_datetime(ref["origin"]).dt.tz_convert("UTC")
    ref = ref.rename(columns={"label": "label_ref", "mask": "mask_ref"})
    m = df.merge(ref, on=KEYS4, validate="one_to_one")
    if len(m) != len(df):
        raise RuntimeError(f"key mismatch vs FM labels: {len(m)} vs {len(df)}")
    scored = m[KEYS4 + ["pred"]].copy()
    scored["label"] = m["label_ref"]
    scored["mask"] = m["mask_ref"]
    sc = score(scored, len(failures), len(windows) + len(failures), BLOCK)
    sc["config"] = cfg_id
    sc["D"] = D
    sc["H_points"] = H
    sc["labels"] = str(FM_POINTS)
    sc["mask_check"] = "merged one_to_one on FM original labels/mask, " \
                       "lead_idx < H; restore sliced to the same window"
    (out_dir / "score_val.json").write_text(json.dumps(sc, indent=1, default=str))
    return {"config": cfg_id,
            "kelmarsh_rmse": sc["farms"]["Kelmarsh"]["overall"]["rmse"],
            "penmanshiel_rmse": sc["farms"]["Penmanshiel"]["overall"]["rmse"],
            "n_windows": sc["n_windows"], "n_failures": len(failures)}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", default="attn_qkvo",
                    choices=["attn_qkvo", "out_head"])
    ap.add_argument("--D", required=True)
    ap.add_argument("--H", type=int, required=True)
    ap.add_argument("--adapter", action="store_true")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    print(json.dumps(eval_cell(args.arm, args.D, args.H,
                               adapter=args.adapter, device=args.device),
                     indent=1))

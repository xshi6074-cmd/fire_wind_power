"""Evaluate one cold-start cell on the fixed Sep-Oct report set (lead_idx<H).

Predictions: frozen base or fresh base + saved adapter (weights stay as
trained within D; no online refit). Restoration: residual + same-origin NWP
base. Labels/mask: merged from the FM original common labels (float64)
keyed one-to-one; mask consistency is verified, not assumed. Scoring reuses
fm_finetune.evaluate.score on the lead<H subset; points beyond H are dropped,
never zero-filled.
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch

CODE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(CODE_DIR))
from fm_finetune import configs as C  # noqa: E402
from fm_finetune.data import WindowMaker, load_common_keys  # noqa: E402
from fm_finetune.evaluate import score  # noqa: E402
from fm_finetune.models import load_base_model, predict_windows  # noqa: E402
from fm_finetune.train import make_batches  # noqa: E402

RUN_ROOT = Path(os.environ.get("KP_COLD_RUN_ROOT",
                               "/data2/zian/kp_runs/coldstart-grid-20261129"))
FM_RUN_DIR = Path(os.environ.get("KP_RUN_DIR",
                                 "/data2/zian/kp_runs/fm-finetune-20261126-share3"))
FM_POINTS = FM_RUN_DIR / "full_eval/points/frozen__W_DIRECT__chronos2.parquet"
BLOCK = "W_NWP_ERROR"
ARM = "attn_qkvo"
BUDGET_ID = "ep30p5min3cap30000"
KEYS = ["farm", "turbine", "origin", "lead_idx"]


def predict_eval(model, base, batches, device, H):
    """Unified eval predictions: delegates to the shared short-H entry in
    fm_finetune.models.predict_windows (shortctx448_prefix_v1 for timesfm25
    H<=128: single official 448-context forward, truncate_negative=False,
    native prefix, NaN beyond H; legacy path otherwise). Used by formal
    eval; training validation and reload checks use the same entry."""
    return predict_windows(model, base, batches, device, horizon=H)


def eval_cell(base, D, H, adapter=False, device="cuda"):
    from coldstart.arm_blocks import run_tag
    wind_arm = os.environ.get("KP_WIND_ARM") or None
    cleaning = os.environ.get("KP_CLEANING") or "original"

    cfg = C.SHARED
    cell = f"D{D}_H{H}"
    cfg_id = f"{BLOCK}__{base}__{ARM}__{cell}__{BUDGET_ID}" if adapter else \
        f"frozen__{BLOCK}__{base}__{cell}"
    cfg_id = cfg_id + run_tag(wind_arm, cleaning)
    out_dir = RUN_ROOT / "eval" / cfg_id
    out_dir.mkdir(parents=True, exist_ok=True)

    model = load_base_model(base, C.MODELS[base]["snapshot"], device=device)
    if adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(
            model, RUN_ROOT / "runs" /
            (f"{BLOCK}__{base}__{ARM}__{cell}__{BUDGET_ID}"
             + run_tag(wind_arm, cleaning)) / "best_adapter")
    model.eval()

    from coldstart.arm_blocks import make_window_maker, run_tag
    wind_arm = os.environ.get("KP_WIND_ARM") or None
    cleaning = os.environ.get("KP_CLEANING") or "original"
    maker = make_window_maker(wind_arm, cleaning, stage="report")
    keys = load_common_keys(FM_RUN_DIR, cfg, "val")
    windows, failures = [], []
    for farm, turbine, origin in keys:
        origin = pd.Timestamp(origin)
        rec, _ = maker.make_window(farm, turbine, origin)
        if rec is None:
            failures.append((farm, turbine, str(origin)))
        else:
            windows.append(rec)
    # timesfm25 inference batch 32 (profiled 2026-12-01: 1.66x faster than 8,
    # peak 4 GiB, max per-point diff 5.9e-6 m/s from bf16 kernel reduction
    # order - immaterial at the 1e-4 reporting precision; labels/mask/scoring
    # path unchanged). Other bases keep the original batch 8.
    eval_bs = 32 if base == "timesfm25" else 8
    preds = predict_eval(model, base, list(make_batches(windows, eval_bs)),
                         device, H)

    rows = []
    for w, p in zip(windows, preds):
        restored = np.asarray(p, dtype=np.float64) + w["restore"]
        for j in range(H):
            rows.append({"farm": w["farm"], "turbine": w["turbine"],
                         "origin": pd.Timestamp(w["origin"]), "lead_idx": j,
                         "pred": float(restored[j])})
    df = pd.DataFrame(rows)
    df.to_parquet(out_dir / "points_val.parquet", index=False)

    ref = pd.read_parquet(FM_POINTS, columns=KEYS + ["label", "mask"])
    ref = ref[ref["lead_idx"] < H]
    ref["origin"] = pd.to_datetime(ref["origin"]).dt.tz_convert("UTC")
    ref = ref.rename(columns={"label": "label_ref", "mask": "mask_ref"})
    m = df.merge(ref, on=KEYS, validate="one_to_one")
    if len(m) != len(df):
        raise RuntimeError(f"key mismatch vs FM labels: {len(m)} vs {len(df)}")
    scored = m[KEYS + ["pred"]].copy()
    scored["label"] = m["label_ref"]
    scored["mask"] = m["mask_ref"]
    sc = score(scored, len(failures), len(windows) + len(failures), BLOCK)
    sc["config"] = cfg_id
    sc["D"] = D
    sc["H_points"] = H
    sc["labels"] = str(FM_POINTS)
    sc["mask_check"] = "merged one_to_one on FM original labels/mask"
    if base == "timesfm25":
        sc["eval_path"] = "shortctx448_prefix_v1"
    (out_dir / "score_val.json").write_text(json.dumps(sc, indent=1, default=str))
    return {"config": cfg_id,
            "kelmarsh_rmse": sc["farms"]["Kelmarsh"]["overall"]["rmse"],
            "penmanshiel_rmse": sc["farms"]["Penmanshiel"]["overall"]["rmse"],
            "n_failures": len(failures)}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True, choices=["chronos2", "timesfm25"])
    ap.add_argument("--D", required=True)
    ap.add_argument("--H", type=int, required=True)
    ap.add_argument("--adapter", action="store_true")
    args = ap.parse_args()
    print(json.dumps(eval_cell(args.base, args.D, args.H,
                               adapter=args.adapter), indent=1))

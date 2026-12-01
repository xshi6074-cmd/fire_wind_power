"""Cold-start short-horizon wind: one cell of QKVO residual LoRA fine-tuning,
budget ep30p5min3cap30000 (epoch traversal + within-D early stop).

Budget (user decision 2026-11-29, overrides the fixed 300-step probe):
- one epoch = one full no-replacement traversal of the D train manifest;
- <=30 epochs, >=3 epochs, patience 5 epoch-level within-D evaluations,
  absolute optimizer-step cap 30000;
- lr 1e-5, LoRA r=8/alpha=16, effective batch 32 windows; eval once per full
  epoch on the within-D fixed selection subset (report set never used);
- end-of-epoch partial accumulation is flushed as one optimizer step;
- summary records optimizer_steps, windows_seen, effective_epochs,
  best_epoch/step, stop_reason (patience/epoch_cap/step_cap).
Formal runs start from the pristine base with fresh LoRA; no warm start from
old 300-step adapters. Run dir is budget-versioned so old probe artifacts
stay untouched.
"""
import argparse
import json
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

CODE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(CODE_DIR))
from fm_finetune import configs as C  # noqa: E402
from fm_finetune import models  # noqa: E402
from fm_finetune.data import WindowMaker  # noqa: E402
from fm_finetune.models import (attach_lora, batch_loss,  # noqa: E402
                                check_update_and_reload, load_base_model,
                                predict_windows)
from fm_finetune.train import make_batches, primary_metric, set_seed  # noqa: E402
from coldstart.manifest import load_keys  # noqa: E402

RUN_ROOT = Path(__import__("os").environ.get(
    "KP_COLD_RUN_ROOT", "/data2/zian/kp_runs/coldstart-grid-20261129"))
BLOCK = "W_NWP_ERROR"
ARM = "attn_qkvo"
BUDGET_ID = "ep30p5min3cap30000"
MAX_EPOCHS = 30
MIN_EPOCHS = 3
PATIENCE = 5
STEP_CAP = 30000


def build_windows(keys, H_points, maker):
    lead_ok = np.arange(C.SHARED["future_points"]) < H_points
    windows = []
    for k in keys:
        rec, _ = maker.make_window(k["farm"], k["turbine"],
                                   pd.Timestamp(k["origin"]))
        if rec is None:
            raise RuntimeError(f"manifest key failed to build: {k}")
        rec["label_mask"] = rec["label_mask"] & lead_ok
        windows.append(rec)
    return windows


def train_cell(base, D, H, smoke=False, device="cuda"):
    from coldstart.arm_blocks import run_tag
    wind_arm = os.environ.get("KP_WIND_ARM") or None
    cleaning = os.environ.get("KP_CLEANING") or "original"

    cfg = C.SHARED
    set_seed(cfg["seed"])
    cell = f"D{D}_H{H}"
    cfg_id = f"{BLOCK}__{base}__{ARM}__{cell}"
    suffix = "__smoke" if smoke else ""
    from coldstart.arm_blocks import run_tag
    out_dir = RUN_ROOT / "runs" / (f"{cfg_id}__{BUDGET_ID}"
                                   + run_tag(wind_arm, cleaning) + suffix)
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "train_log.jsonl"

    def log(event):
        event["t"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        with log_path.open("a") as fh:
            fh.write(json.dumps(event) + "\n")

    model = load_base_model(base, C.MODELS[base]["snapshot"], device=device)
    peft_model, arm_report = attach_lora(model, base, ARM, cfg["lora"])
    wind_arm = os.environ.get("KP_WIND_ARM") or None
    cleaning = os.environ.get("KP_CLEANING") or "original"
    log({"event": "arm_verified", **arm_report, "config": cfg_id,
         "budget": BUDGET_ID})

    from coldstart.arm_blocks import make_window_maker
    maker = make_window_maker(wind_arm, cleaning, stage="train")
    d_dir = RUN_ROOT / "manifests" / cell
    train_keys = load_keys(d_dir, "train")
    select_keys = load_keys(d_dir, "select")
    if smoke:
        train_keys = train_keys[:64]
    train_windows = build_windows(train_keys, H, maker)
    val_windows = build_windows(select_keys, H, maker)
    log({"event": "data", "n_train": len(train_windows),
         "n_val": len(val_windows)})

    micro_batch = 8
    accum = max(1, cfg["effective_batch"] // micro_batch)
    opt = torch.optim.AdamW([p for p in peft_model.parameters() if p.requires_grad],
                            lr=cfg["learning_rate"])
    max_epochs = 2 if smoke else MAX_EPOCHS
    rng = random.Random(cfg["seed"])
    best = {"metric": float("inf"), "epoch": -1, "step": -1}
    stale = 0
    step, windows_seen = 0, 0
    stop_reason = "epoch_cap"
    t_start = time.time()
    for epoch in range(1, max_epochs + 1):
        peft_model.train()
        rng.shuffle(train_windows)
        micro = 0
        for batch in make_batches(train_windows, micro_batch):
            loss = batch_loss(peft_model, base, batch) / accum
            if not torch.isfinite(loss):
                raise RuntimeError(
                    f"non-finite training loss at epoch {epoch} "
                    f"(base={base}); refusing to continue")
            loss.backward()
            micro += 1
            windows_seen += len(batch["hist"])
            if micro % accum == 0:
                opt.step()
                opt.zero_grad(set_to_none=True)
                step += 1
                log({"event": "step", "step": step, "epoch": epoch,
                     "loss": float(loss) * accum})
                if step >= STEP_CAP:
                    break
        # flush the partial accumulation at the epoch end as one step
        if micro % accum != 0 and step < STEP_CAP:
            opt.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            log({"event": "step", "step": step, "epoch": epoch,
                 "loss": float(loss) * accum, "partial_flush": True})
        peft_model.eval()
        preds = predict_windows(peft_model, base,
                                list(make_batches(val_windows, micro_batch)),
                                device, horizon=H)
        metric = primary_metric(preds, val_windows, BLOCK)
        log({"event": "eval", "epoch": epoch, "step": step,
             "primary_metric": metric})
        if metric < best["metric"]:
            best = {"metric": metric, "epoch": epoch, "step": step}
            peft_model.save_pretrained(out_dir / "best_adapter")
            log({"event": "checkpoint", **best})
            stale = 0
        elif epoch >= MIN_EPOCHS:
            stale += 1
        if step >= STEP_CAP:
            stop_reason = "step_cap"
            break
        if stale >= PATIENCE:
            stop_reason = "patience"
            break
    peft_model.eval()
    evidence = check_update_and_reload(
        peft_model, base, ARM, C.MODELS[base]["snapshot"], cfg["lora"],
        lambda: next(make_batches(train_windows[:micro_batch], micro_batch)),
        device=device, horizon=H)
    summary = {"config": cfg_id, "budget_id": BUDGET_ID, "D": D,
               "wind_arm": wind_arm or "none", "cleaning": cleaning,
               "H_points": H, "best": best, "stop_reason": stop_reason,
               "epochs": epoch, "optimizer_steps": step,
               "windows_seen": windows_seen,
               "effective_epochs": windows_seen / max(len(train_windows), 1),
               "wall_seconds": time.time() - t_start,
               "train_path": ((models.TF25_AR144_PATH if H > 128
                               else models.TF25_TRAIN_PATH)
                              if base == "timesfm25" else "native"),
               "arm": arm_report["matched_modules"],
               "trainable_params": arm_report["trainable_params"],
               "update_reload_evidence": evidence,
               "n_train": len(train_windows), "n_select": len(val_windows)}
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=1))
    log({"event": "done", **summary})
    return summary


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True, choices=["chronos2", "timesfm25"])
    ap.add_argument("--D", required=True)
    ap.add_argument("--H", type=int, required=True)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    print(json.dumps(train_cell(args.base, args.D, args.H, smoke=args.smoke,
                                device=args.device), indent=1))

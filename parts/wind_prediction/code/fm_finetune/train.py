"""Training loop for one of the twelve configs.

Fixed protocol: LoRA r=8/alpha=16/dropout=0/bias=none; seed 42; AdamW lr=1e-5;
<=300 optimizer steps; effective batch 32 windows (gradient accumulation keeps
the effective batch unchanged when memory is tight); native model loss only;
checkpoint selection every 50 steps on a pre-fixed validation subset using the
block's primary metric (wind RMSE m/s, power nRMSE). Train and validation
windows come only from the manifest common intersection (all three blocks
usable); the selection subset is one shared file for all blocks/bases/arms,
so paired scoring always sees identical origins and masks.
"""

import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from . import configs as C
from .data import WindowMaker, load_common_keys
from .models import (attach_lora, batch_loss, load_base_model, predict_windows,
                     resolve_targets)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def collect_windows(block, split, cfg, run_dir, limit=None, turbines=None, seed=42):
    """Windows for one block, restricted to the manifest common intersection
    ((farm, turbine, origin) usable in ALL three blocks). The manifest is the
    only source of sample membership; without it this raises BlockedError."""
    maker = WindowMaker(block, cfg["history_points"], cfg["future_points"])
    windows = []
    skipped = 0
    for farm, turbine, origin in load_common_keys(run_dir, cfg, split):
        if turbines is not None and (farm, turbine) not in turbines:
            continue
        rec, _ = maker.make_window(farm, turbine, origin)
        if rec is not None:
            windows.append(rec)
        else:
            skipped += 1  # manifest stale vs current data; verify-manifest gates this
    if skipped:
        print(f"warning: {skipped} manifest-common windows failed to build for {block}",
              file=sys.stderr)
    rng = random.Random(seed)
    rng.shuffle(windows)
    if limit:
        windows = windows[:limit]
    return windows


def fixed_val_subset(block, base, cfg, run_dir, n=256):
    """Pre-fixed selection subset from the manifest common val intersection.
    One shared file for ALL blocks/bases/arms: keys come from the common
    intersection with the fixed seed, so checkpoint selection and paired
    scoring see identical (farm, turbine, origin) samples and masks."""
    path = Path(run_dir) / "val_subsets" / "common.json"
    if path.exists():
        keys = json.loads(path.read_text())
    else:
        windows = collect_windows(block, "val", cfg, run_dir, seed=cfg["seed"])
        keys = [{"farm": w["farm"], "turbine": w["turbine"], "origin": str(w["origin"])}
                for w in windows[:n]]
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(keys, indent=1))
    maker = WindowMaker(block, cfg["history_points"], cfg["future_points"])
    out = []
    for k in keys:
        rec, _ = maker.make_window(k["farm"], k["turbine"], pd.Timestamp(k["origin"]))
        if rec is not None:
            out.append(rec)
    return out


def primary_metric(preds, windows, block):
    errs, rated = [], 2050.0
    for p, w in zip(preds, windows):
        mask = np.asarray(w["label_mask"], dtype=bool)
        if not mask.any():
            continue
        e = (np.asarray(p)[mask] - np.asarray(w["label"])[mask])
        errs.append(np.mean(e ** 2))
    rmse = float(np.sqrt(np.mean(errs)))
    return rmse / rated if block.startswith("P_") else rmse


def make_batches(windows, batch_size):
    for i in range(0, len(windows), batch_size):
        chunk = windows[i:i + batch_size]
        yield {"hist": np.stack([w["hist"] for w in chunk]),
               "label": np.stack([w["label"] for w in chunk]),
               "label_mask": np.stack([w["label_mask"] for w in chunk])}


def train_config(cfg_id, run_dir, device="cuda", micro_batch=8,
                 train_limit=None, val_limit=None, smoke=False):
    c = next(c for c in C.CONFIGS if c["config_id"] == cfg_id)
    cfg = C.SHARED
    set_seed(cfg["seed"])
    out_dir = Path(run_dir) / "runs" / cfg_id
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "train_log.jsonl"

    def log(event):
        event["t"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        with log_path.open("a") as fh:
            fh.write(json.dumps(event) + "\n")

    model = load_base_model(c["base"], C.MODELS[c["base"]]["snapshot"], device=device)
    peft_model, arm_report = attach_lora(model, c["base"], c["arm"], cfg["lora"])
    log({"event": "arm_verified", **arm_report, "config": cfg_id})

    if smoke:
        train_windows = collect_windows(c["block"], "train", cfg, run_dir, limit=64,
                                        turbines=[("Kelmarsh", "Kelmarsh_01")],
                                        seed=cfg["seed"])
        val_windows = train_windows[:16]
    else:
        train_windows = collect_windows(c["block"], "train", cfg, run_dir, seed=cfg["seed"])
        val_windows = fixed_val_subset(c["block"], c["base"], cfg, run_dir)
        if val_limit:
            val_windows = val_windows[:val_limit]
    log({"event": "data", "n_train": len(train_windows), "n_val": len(val_windows)})

    accum = max(1, cfg["effective_batch"] // micro_batch)
    opt = torch.optim.AdamW([p for p in peft_model.parameters() if p.requires_grad],
                            lr=cfg["learning_rate"])
    max_steps = 2 if smoke else cfg["max_optimizer_steps"]
    eval_every = 1 if smoke else cfg["eval_every_steps"]

    rng = random.Random(cfg["seed"])
    best = {"metric": float("inf"), "step": -1}
    step, micro = 0, 0
    peft_model.train()
    while step < max_steps:
        rng.shuffle(train_windows)
        for batch in make_batches(train_windows, micro_batch):
            loss = batch_loss(peft_model, c["base"], batch) / accum
            loss.backward()
            micro += 1
            if micro % accum == 0:
                opt.step()
                opt.zero_grad(set_to_none=True)
                step += 1
                log({"event": "step", "step": step, "loss": float(loss) * accum})
                if step % eval_every == 0:
                    peft_model.eval()
                    preds = predict_windows(peft_model, c["base"],
                                            list(make_batches(val_windows, micro_batch)), device)
                    metric = primary_metric(preds, val_windows, c["block"])
                    log({"event": "eval", "step": step, "primary_metric": metric})
                    if metric < best["metric"]:
                        best = {"metric": metric, "step": step}
                        peft_model.save_pretrained(out_dir / "best_adapter")
                        log({"event": "checkpoint", **best})
                    peft_model.train()
                if step >= max_steps:
                    break
    summary = {"config": cfg_id, "best": best, "steps": step,
               "arm": arm_report["matched_modules"],
               "trainable_params": arm_report["trainable_params"]}
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=1))
    return summary

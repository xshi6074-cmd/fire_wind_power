"""Pretrain Chronos-2 LoRA on the T1 synthetic corpus.

Each sample: hist = synthetic NWP forecast (432 x 10-min), label = truth - forecast
(residual, same target as W_NWP_ERROR), mask = finite.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
CODE = Path("/data/dj/wind-agent/repo/pipeline/single_farm/code")
sys.path.insert(0, str(CODE))
from fm_finetune import configs as C  # noqa: E402
from fm_finetune.models import attach_lora, batch_loss, load_base_model  # noqa: E402

H = 144
CTX = 432


def load_series(path: Path, kind: str):
    import pandas as pd
    d = pd.read_parquet(path)
    out = []
    for (site, var), g in d.groupby(["site", "variant"]):
        g = g.sort_values("valid_time")
        out.append((kind, site, int(var), g.forecast.to_numpy(np.float32),
                    g.truth.to_numpy(np.float32)))
    return out


def make_windows(series, n, seed=0, dyn_frac=0.25, multi_frac=0.0, truth_frac=0.0):
    rng = np.random.default_rng(seed)
    dyn = [s for s in series if s[0] == "dyn"]
    smooth = [s for s in series if s[0] == "smooth"]
    multi = [s for s in series if s[0] == "multi"]
    wins = []
    for _ in range(n):
        r = rng.random()
        if dyn and r < dyn_frac:
            pool = dyn
        elif multi and r < dyn_frac + multi_frac:
            pool = multi
        else:
            pool = smooth or dyn or multi
        kind, site, var, fc, tr = pool[rng.integers(len(pool))]
        o = int(rng.integers(CTX, len(fc) - H))
        if rng.random() < truth_frac:
            hist = tr[o - CTX:o]
            lab = tr[o:o + H] - tr[o - 1]
        else:
            hist = fc[o - CTX:o]
            lab = tr[o:o + H] - fc[o:o + H]
        mask = np.isfinite(hist).all() and np.isfinite(lab).all()
        if mask:
            wins.append((hist.copy(), lab.copy()))
    return wins


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--windows", type=int, default=12000)
    ap.add_argument("--out", default="/data/dj/wind-agent/runs/synth_pretrain/adapter")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--seed", type=int, default=20261204)
    ap.add_argument("--dyn_frac", type=float, default=0.25)
    ap.add_argument("--multi_frac", type=float, default=0.0)
    ap.add_argument("--truth_frac", type=float, default=0.0)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    series = []
    for p in Path("/data/dj/wind-agent/data/synthetic_v2").glob("t1_*.parquet"):
        kind = "smooth" if "smooth" in p.name else ("multi" if "multi" in p.name else "dyn")
        series += load_series(p, kind)
    print("series", len(series), flush=True)
    wins = make_windows(series, args.windows, seed=args.seed,
                        dyn_frac=args.dyn_frac, multi_frac=args.multi_frac,
                        truth_frac=args.truth_frac)
    print("windows", len(wins), flush=True)

    model = load_base_model("chronos2", C.MODELS["chronos2"]["snapshot"], device=args.device)
    peft, rep = attach_lora(model, "chronos2", "attn_qkvo", C.SHARED["lora"])
    print(json.dumps(rep), flush=True)
    peft.train()
    opt = torch.optim.AdamW([p for p in peft.parameters() if p.requires_grad], lr=1e-4)

    def batches():
        order = np.random.default_rng(0).permutation(len(wins))
        for i in range(0, len(order) - args.batch + 1, args.batch):
            idx = order[i:i + args.batch]
            yield {"hist": np.stack([wins[j][0] for j in idx]),
                   "label": np.stack([wins[j][1] for j in idx]),
                   "label_mask": np.ones((len(idx), H), np.float32)}

    it = batches()
    t0 = time.time()
    losses = []
    for step in range(1, args.steps + 1):
        try:
            b = next(it)
        except StopIteration:
            it = batches(); b = next(it)
        opt.zero_grad(set_to_none=True)
        loss = batch_loss(peft, "chronos2", b)
        loss.backward()
        torch.nn.utils.clip_grad_norm_([p for p in peft.parameters() if p.requires_grad], 1.0)
        opt.step()
        losses.append(float(loss))
        if step % 50 == 0:
            print(f"step {step} loss {np.mean(losses[-50:]):.4f} "
                  f"{time.time()-t0:.0f}s", flush=True)
    Path(args.out).mkdir(parents=True, exist_ok=True)
    peft.save_pretrained(args.out)
    Path(args.out, "pretrain_meta.json").write_text(json.dumps({
        "steps": args.steps, "windows": len(wins), "final_loss": float(np.mean(losses[-50:])),
        "wall_seconds": time.time() - t0}, indent=1))
    print("saved", args.out)


if __name__ == "__main__":
    main()

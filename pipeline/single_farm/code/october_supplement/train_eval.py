"""Train / evaluate the single-point GEFS adaptation for one seed.

Commands:
  build   --split train|val --limit N     build window tensors (once, shared)
  stats                                  compute train-split normalization stats
  train   --seed 42                      train on this process's GPU, early stop
                                         on the shared 256-window val subset
  predict --seed 42                      full-val per-point export + official score

Selection: best masked validation loss on val_subsets/common.json (256 windows,
same subset as the FM protocol). Loss: MSE + 1.0 * strong-wind (>=8 m/s)
underprediction penalty on masked points, units m/s. No clipping.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

CODE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(CODE_DIR))
sys.path.insert(0, str(CODE_DIR.parents[2] / "wind" / "code"))
from fm_finetune.evaluate import score  # noqa: E402
from october_supplement.dataset import (FUT, build_split,  # noqa: E402
                                        compute_stats, ensure_target_first)
from october_supplement.model import WindNetSP  # noqa: E402
from wind_forecast.losses import wind_loss  # noqa: E402

RUN_DIR = Path(os.environ.get("KP_OCT_RUN_DIR",
                              "/data2/zian/kp_runs/october-supplement-20261128"))
FM_RUN_DIR = Path(os.environ.get("KP_RUN_DIR",
                                 "/data2/zian/kp_runs/fm-finetune-20261126-share3"))
BATCH = 64
EPOCHS = 60
PATIENCE = 10
LR = 1e-3
CLIP = 1.0
STRONG_WEIGHT = 1.0


def load_records(path):
    return np.load(path, allow_pickle=True)["records"]


def apply_stats(records, stats):
    out = []
    wm, ws = stats["wind_mean"], stats["wind_std"]
    gm = np.asarray(stats["weather_mean"], dtype=np.float32)
    gs = np.asarray(stats["weather_std"], dtype=np.float32)
    for r in records:
        r = ensure_target_first(r)
        x = r["x"].copy()
        x[:, :, 0] = (np.nan_to_num(x[:, :, 0], nan=wm) - wm) / ws
        w = r["weather"].copy()
        w[:, :4] = (w[:, :4] - gm) / gs
        w[:, :4] *= (r["weather"][:, 4:] < 0.5)  # missing -> 0 after standardize
        r2 = dict(r)
        r2["x"] = x
        r2["weather"] = w
        # masked-out NaN labels: excluded from the loss, but NaN would still
        # poison autograd (0 * NaN = NaN), so fill them
        r2["y"] = np.nan_to_num(r["y"], nan=0.0).astype(np.float32)
        out.append(r2)
    return out


def farm_batches(records, idx, batch):
    """Yield same-farm index slices (stations differ Kelmarsh vs Penmanshiel)."""
    by_farm = {}
    for i in idx:
        by_farm.setdefault(records[i]["farm"], []).append(i)
    out = []
    for farm, inds in by_farm.items():
        for i in range(0, len(inds), batch):
            out.append(inds[i:i + batch])
    return out


def to_batch(records, idx, device):
    sel = [records[i] for i in idx]
    b = {
        "weather": torch.from_numpy(np.stack([r["weather"] for r in sel])),
        "x": torch.from_numpy(np.stack([r["x"] for r in sel])),
        "geometry": torch.from_numpy(np.stack([r["geometry"] for r in sel])),
        "past_time": torch.from_numpy(np.stack([r["past_time"] for r in sel])),
        "future_time": torch.from_numpy(np.stack([r["future_time"] for r in sel])),
        "ids": torch.from_numpy(np.stack([r["ids"] for r in sel])),
        "grid_prior": torch.from_numpy(np.stack([r["grid_prior"] for r in sel])),
        "y": torch.from_numpy(np.stack([r["y"] for r in sel])),
        "mask": torch.from_numpy(np.stack([r["mask"] for r in sel])),
    }
    return {k: v.to(device) for k, v in b.items()}


def selection_indices(val_records):
    common = json.loads((FM_RUN_DIR / "val_subsets/common.json").read_text())
    wanted = {(c["farm"], c["turbine"], str(pd.Timestamp(c["origin"])))
              for c in common}
    have = {(r["farm"], r["turbine"], r["origin"]): i
            for i, r in enumerate(val_records)}
    idx = [have[k] for k in wanted if k in have]
    if len(idx) != 256:
        raise RuntimeError(f"selection subset mismatch: {len(idx)}/256")
    return idx


def masked_val_loss(model, records, idx, device, batch=256):
    model.eval()
    total, n = 0.0, 0
    with torch.no_grad():
        for inds in farm_batches(records, idx, batch):
            b = to_batch(records, inds, device)
            pred = model.predict_speed(b)
            m = int(b["mask"].sum())
            total += float(wind_loss(pred, b["y"], b["mask"], STRONG_WEIGHT)) * m
            n += m
    return total / max(n, 1)


def cmd_build(args):
    RUN_DIR.mkdir(parents=True, exist_ok=True)
    out = RUN_DIR / f"windows_{args.split}.npz"
    n = build_split(FM_RUN_DIR, args.split, out, limit=args.limit,
                    keys_out=RUN_DIR / f"keys_{args.split}.json")
    print(json.dumps({"split": args.split, "n": n, "out": str(out)}))


def cmd_stats(_args):
    stats = compute_stats(RUN_DIR / "windows_train.npz", RUN_DIR / "stats.json")
    print(json.dumps(stats))


def cmd_train(args):
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    stats = json.loads((RUN_DIR / "stats.json").read_text())
    train = apply_stats(load_records(RUN_DIR / "windows_train.npz"), stats)
    val = apply_stats(load_records(RUN_DIR / "windows_val.npz"), stats)
    sel_idx = selection_indices(val)
    if args.limit_train:
        train = train[:args.limit_train]
    model = WindNetSP(n_sites=20).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=LR)
    best, stale, best_state, history = float("inf"), 0, None, []
    epochs = args.limit_epochs or EPOCHS
    for epoch in range(1, epochs + 1):
        t0 = time.time()
        model.train()
        order = np.random.permutation(len(train))
        batches = farm_batches(train, order, BATCH)
        np.random.shuffle(batches)
        total, n = 0.0, 0
        for inds in batches:
            b = to_batch(train, inds, device)
            if not int(b["mask"].sum()):
                continue
            opt.zero_grad(set_to_none=True)
            loss = wind_loss(model.predict_speed(b), b["y"], b["mask"], STRONG_WEIGHT)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), CLIP)
            opt.step()
            m = int(b["mask"].sum())
            total += float(loss.detach()) * m
            n += m
        val_loss = masked_val_loss(model, val, sel_idx, device)
        history.append({"epoch": epoch, "train_loss": total / max(n, 1),
                        "val_loss": val_loss, "seconds": time.time() - t0})
        print(json.dumps(history[-1]), flush=True)
        if val_loss < best - 1e-5:
            best, stale = val_loss, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            best_epoch = epoch
        else:
            stale += 1
        if stale >= PATIENCE:
            break
    model.load_state_dict(best_state)
    out = RUN_DIR / f"seed{args.seed}"
    out.mkdir(exist_ok=True)
    torch.save({"state_dict": best_state, "seed": args.seed,
                "best_epoch": best_epoch, "best_val_loss": best,
                "history": history, "config": {
                    "lr": LR, "batch": BATCH, "epochs": epochs, "patience": PATIENCE,
                    "clip": CLIP, "strong_weight": STRONG_WEIGHT, "dropout": 0.05,
                    "n_params": sum(p.numel() for p in model.parameters())}},
               out / "model.pt")
    print(json.dumps({"seed": args.seed, "best_epoch": best_epoch,
                      "best_val_loss": best, "saved": str(out / "model.pt")}))


def cmd_predict(args):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    stats = json.loads((RUN_DIR / "stats.json").read_text())
    val = apply_stats(load_records(RUN_DIR / "windows_val.npz"), stats)
    ckpt = torch.load(RUN_DIR / f"seed{args.seed}" / "model.pt",
                      map_location=device, weights_only=False)
    model = WindNetSP(n_sites=20).to(device)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    rows = []
    with torch.no_grad():
        for inds in farm_batches(val, range(len(val)), 512):
            b = to_batch(val, inds, device)
            pred = model.predict_speed(b).cpu().numpy()
            for k, i in enumerate(inds):
                r = val[i]
                origin = pd.Timestamp(r["origin"])
                for j in range(FUT):
                    rows.append({"farm": r["farm"], "turbine": r["turbine"],
                                 "origin": origin, "lead_idx": j,
                                 "pred": float(pred[k, j]), "label": float(r["y"][j]),
                                 "mask": bool(r["mask"][j])})
    df = pd.DataFrame(rows)
    out = RUN_DIR / f"seed{args.seed}"
    df.to_parquet(out / "points_val.parquet", index=False)
    sc = score(df[["farm", "turbine", "origin", "lead_idx", "pred", "label", "mask"]],
               0, len(val), "W_DIRECT")
    sc["seed"] = args.seed
    sc["best_epoch"] = ckpt["best_epoch"]
    (out / "score_val.json").write_text(json.dumps(sc, indent=1, default=str))
    print(json.dumps({"seed": args.seed, "windows": len(val),
                      "kelmarsh_rmse": sc["farms"]["Kelmarsh"]["overall"]["rmse"],
                      "penmanshiel_rmse": sc["farms"]["Penmanshiel"]["overall"]["rmse"]}))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("build")
    p.add_argument("--split", required=True, choices=["train", "val"])
    p.add_argument("--limit", type=int, default=None)
    p.set_defaults(fn=cmd_build)
    p = sub.add_parser("stats")
    p.set_defaults(fn=cmd_stats)
    p = sub.add_parser("train")
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--limit-train", type=int, default=None)
    p.add_argument("--limit-epochs", type=int, default=None)
    p.set_defaults(fn=cmd_train)
    p = sub.add_parser("predict")
    p.add_argument("--seed", type=int, required=True)
    p.set_defaults(fn=cmd_predict)
    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()

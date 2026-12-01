"""Cold-start cells for the October single-point GEFS adaptation.

Trains WindNetSP from scratch per (D,H): tensors built only from the shared
cold-start D manifest keys (same origins as the FM cells), normalization
stats from those D windows only, selection on the within-D fixed 256 subset
(loss and selection masked to lead<H, never zero-filled), fixed training
config (seed 42, AdamW 1e-3, batch 64, <=60 epochs, patience 10). Report-set
prediction reuses the fix1 window cache (identical origins/masks) with
ensure_target_first ordering; scoring uses the FM original float64 labels
merged one-to-one, lead<H subset.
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
from fm_finetune import configs as C  # noqa: E402
from fm_finetune.data import STEP_NS, WindowMaker  # noqa: E402
from fm_finetune.evaluate import score  # noqa: E402
from coldstart.manifest import load_keys  # noqa: E402
from october_supplement.dataset import (FUT, SITE_ID, STATIC, WEATHER_VARS,  # noqa: E402
                                        calendar_features, compute_stats,
                                        ensure_target_first, geometry_matrix,
                                        station_history, target_order,
                                        turbine_coords, weather_for_origin)
from october_supplement.train_eval import (apply_stats, farm_batches,  # noqa: E402
                                           to_batch)
from october_supplement.model import WindNetSP  # noqa: E402
from wind_forecast.losses import wind_loss  # noqa: E402

RUN_ROOT = Path(os.environ.get("KP_COLD_RUN_ROOT",
                               "/data2/zian/kp_runs/coldstart-grid-20261129"))
FM_RUN_DIR = Path(os.environ.get("KP_RUN_DIR",
                                 "/data2/zian/kp_runs/fm-finetune-20261126-share3"))
FM_POINTS = Path(os.environ.get(
    "KP_LABEL_REF",
    FM_RUN_DIR / "full_eval/points/frozen__W_DIRECT__chronos2.parquet"))
FIX1_VAL = Path("/data2/zian/kp_runs/october-supplement-fix1-20261128/windows_val.npz")
KEYS4 = ["farm", "turbine", "origin", "lead_idx"]
BATCH = 64
EPOCHS = 60
PATIENCE = 10
LR = 1e-3
CLIP = 1.0
STRONG_WEIGHT = 1.0


def build_d_tensors(D, H):
    """October-style tensors from the shared D manifest train keys (cached per D)."""
    cache = RUN_ROOT / "manifests" / f"D{D}_H{H}" / "october_train.npz"
    keys = load_keys(RUN_ROOT / "manifests" / f"D{D}_H{H}", "train")
    if cache.exists():
        return np.load(cache, allow_pickle=True)["records"]
    maker = WindowMaker("W_DIRECT", C.SHARED["history_points"],
                        C.SHARED["future_points"])
    coords = turbine_coords()
    records = []
    for k in keys:
        farm, turbine = k["farm"], k["turbine"]
        origin = pd.Timestamp(k["origin"])
        rec, reason = maker.make_window(farm, turbine, origin)
        if rec is None:
            raise RuntimeError(f"shared-manifest key not buildable for "
                               f"W_DIRECT: {k}: {reason}")
        origin_ns = int(origin.value)
        hist_start_ns = origin_ns - (288 - 1) * STEP_NS
        x, hist_times = station_history(maker, farm, turbine, hist_start_ns)
        weather, wmissing, prior = weather_for_origin(maker, farm, origin_ns)
        if prior is None:
            weather = np.zeros((FUT, 4)); wmissing = np.ones((FUT, 4), dtype=bool)
            prior = np.zeros(FUT)
        fut_times = origin_ns + (1 + np.arange(FUT)) * STEP_NS
        order = target_order(farm, turbine)
        records.append({
            "farm": farm, "turbine": turbine, "origin": str(origin),
            "target_first": True,
            "x": x[:, order], "weather": np.concatenate(
                [weather, wmissing.astype(np.float32)], axis=-1).astype(np.float32),
            "geometry": geometry_matrix(farm, turbine, coords)[order],
            "past_time": calendar_features(hist_times),
            "future_time": calendar_features(fut_times),
            "ids": np.array([SITE_ID[STATIC[farm]["turbines"][j]] for j in order],
                            dtype=np.int64),
            "grid_prior": prior.astype(np.float32),
            "y": rec["label"].astype(np.float32),
            "mask": rec["label_mask"].astype(bool),
        })
    np.savez(cache, records=np.array(records, dtype=object), allow_pickle=True)
    return np.load(cache, allow_pickle=True)["records"]


def train_oct(D, H, smoke=False, device="cuda"):
    cell = f"D{D}_H{H}"
    suffix = "__smoke" if smoke else ""
    out_dir = RUN_ROOT / "runs" / f"october_sp__{cell}{suffix}"
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(42)
    np.random.seed(42)
    train = list(build_d_tensors(D, H))
    if smoke:
        train = train[:64]
    stats_path = RUN_ROOT / "manifests" / cell / "stats.json"
    if stats_path.exists():
        stats = json.loads(stats_path.read_text())
    else:
        stats = compute_stats(RUN_ROOT / "manifests" / cell / "october_train.npz",
                              stats_path)
    train = apply_stats(train, stats)
    sel_keys = load_keys(RUN_ROOT / "manifests" / cell, "select")
    # selection tensors are built the same way from the same manifest rules
    maker = WindowMaker("W_DIRECT", C.SHARED["history_points"],
                        C.SHARED["future_points"])
    coords = turbine_coords()
    sel = []
    for k in sel_keys:
        farm, turbine = k["farm"], k["turbine"]
        origin = pd.Timestamp(k["origin"])
        origin_ns = int(origin.value)
        rec, _ = maker.make_window(farm, turbine, origin)
        hist_start_ns = origin_ns - (288 - 1) * STEP_NS
        x, hist_times = station_history(maker, farm, turbine, hist_start_ns)
        weather, wmissing, prior = weather_for_origin(maker, farm, origin_ns)
        if prior is None:
            weather = np.zeros((FUT, 4)); wmissing = np.ones((FUT, 4), dtype=bool)
            prior = np.zeros(FUT)
        fut_times = origin_ns + (1 + np.arange(FUT)) * STEP_NS
        order = target_order(farm, turbine)
        sel.append({"farm": farm, "turbine": turbine, "origin": str(origin),
                    "target_first": True,
                    "x": x[:, order], "weather": np.concatenate(
                        [weather, wmissing.astype(np.float32)], -1).astype(np.float32),
                    "geometry": geometry_matrix(farm, turbine, coords)[order],
                    "past_time": calendar_features(hist_times),
                    "future_time": calendar_features(fut_times),
                    "ids": np.array([SITE_ID[STATIC[farm]["turbines"][j]] for j in order],
                                    dtype=np.int64),
                    "grid_prior": prior.astype(np.float32),
                    "y": rec["label"].astype(np.float32),
                    "mask": rec["label_mask"].astype(bool)})
    sel = apply_stats(sel, stats)
    lead_ok = np.arange(FUT) < H
    model = WindNetSP(n_sites=20).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=LR)
    best, stale, best_state, history = float("inf"), 0, None, []
    epochs = 2 if smoke else EPOCHS
    for epoch in range(1, epochs + 1):
        t0 = time.time()
        model.train()
        order = np.random.permutation(len(train))
        batches = farm_batches(train, order, BATCH)
        np.random.shuffle(batches)
        total, n = 0.0, 0
        for inds in batches:
            b = to_batch(train, inds, device)
            mask = b["mask"] & torch.as_tensor(lead_ok, device=device)
            if not int(mask.sum()):
                continue
            opt.zero_grad(set_to_none=True)
            loss = wind_loss(model.predict_speed(b), b["y"], mask, STRONG_WEIGHT)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), CLIP)
            opt.step()
            m = int(mask.sum())
            total += float(loss.detach()) * m
            n += m
        model.eval()
        vtotal, vn = 0.0, 0
        with torch.no_grad():
            for inds in farm_batches(sel, range(len(sel)), 256):
                b = to_batch(sel, inds, device)
                mask = b["mask"] & torch.as_tensor(lead_ok, device=device)
                m = int(mask.sum())
                vtotal += float(wind_loss(model.predict_speed(b), b["y"], mask,
                                          STRONG_WEIGHT)) * m
                vn += m
        val_loss = vtotal / max(vn, 1)
        history.append({"epoch": epoch, "train_loss": total / max(n, 1),
                        "val_loss": val_loss, "seconds": time.time() - t0})
        print(json.dumps(history[-1]), flush=True)
        if val_loss < best - 1e-5:
            best, stale = val_loss, 0
            best_state = {k: v.detach().cpu().clone()
                          for k, v in model.state_dict().items()}
            best_epoch = epoch
        else:
            stale += 1
        if stale >= PATIENCE:
            break
    model.load_state_dict(best_state)
    torch.save({"state_dict": best_state, "seed": 42, "D": D, "H_points": H,
                "best_epoch": best_epoch, "best_val_loss": best,
                "history": history, "n_train": len(train)},
               out_dir / "model.pt")
    return {"cell": cell, "best_epoch": best_epoch, "best_val_loss": best,
            "n_train": len(train)}


def eval_oct(D, H, device="cuda"):
    cell = f"D{D}_H{H}"
    out_dir = RUN_ROOT / "eval" / f"october_sp__{cell}"
    out_dir.mkdir(parents=True, exist_ok=True)
    stats = json.loads((RUN_ROOT / "manifests" / cell / "stats.json").read_text())
    val = apply_stats(list(np.load(FIX1_VAL, allow_pickle=True)["records"]), stats)
    ckpt = torch.load(RUN_ROOT / "runs" / f"october_sp__{cell}" / "model.pt",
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
                for j in range(H):
                    rows.append({"farm": r["farm"], "turbine": r["turbine"],
                                 "origin": pd.Timestamp(r["origin"]), "lead_idx": j,
                                 "pred": float(pred[k, j])})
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
    sc = score(scored, 0, len(df) // H, "W_DIRECT")
    sc["config"] = f"october_sp__{cell}"
    sc["D"] = D
    sc["H_points"] = H
    (out_dir / "score_val.json").write_text(json.dumps(sc, indent=1, default=str))
    return {"config": f"october_sp__{cell}",
            "kelmarsh_rmse": sc["farms"]["Kelmarsh"]["overall"]["rmse"],
            "penmanshiel_rmse": sc["farms"]["Penmanshiel"]["overall"]["rmse"]}


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["train", "eval"])
    ap.add_argument("--D", type=int, required=True)
    ap.add_argument("--H", type=int, required=True)
    ap.add_argument("--smoke", action="store_true")
    args = ap.parse_args()
    fn = train_oct if args.cmd == "train" else eval_oct
    out = fn(args.D, args.H, smoke=args.smoke) if args.cmd == "train" \
        else fn(args.D, args.H)
    print(json.dumps(out, indent=1, default=str))

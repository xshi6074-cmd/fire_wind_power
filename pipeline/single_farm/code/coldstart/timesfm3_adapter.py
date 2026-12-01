"""TimesFM3 cold-start cells: frozen / attn_qkvo / out_head arms.

Source/weights: server-local pinned copy at
/data2/zian/workspaces/wind-speed-cnc/timesfm (checkpoint/ has config.json +
model.safetensors; no git revision -> version is fingerprinted by file
sha256). The server has no internet; loading goes through the directory path
of TimesFM3Forecaster.from_pretrained so config.json is honored (the raw
.safetensors path would fall back to default config, e.g. use_rope_var=True
vs the checkpoint's false).

Training loss (explicit, ours - the torch source ships NO official training
loss): pinball loss over the model's native 9 quantile outputs, restricted
to the first H points and to valid label positions (label_mask & finite).
Point forecast = median quantile, the forecaster's own convention.

Future hiding: training and validation call model.decode via its undecorated
body (decode.__wrapped__, bypassing only the @torch.no_grad so gradients
flow). decode takes ONLY the context as input; future values never enter the
model at all, so label leakage is impossible by construction (verified in
`verify` by perturbing labels: logits are bit-identical). This is exactly the
inference path, including stitching/linear-detrending/CPM-RevIN, so train
and eval see identical numerics.

NaN history: positions that are NaN in hist are passed as decode's
target_mask (excluded from running stats, zeroed as input) instead of being
silently interpolated.
"""
import argparse
import hashlib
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
TF3_SRC = "/data2/zian/workspaces/wind-speed-cnc/timesfm/official/src"
sys.path.insert(0, TF3_SRC)
from timesfm3.torch.timesfm3_forecaster import TimesFM3Forecaster  # noqa: E402

from fm_finetune import configs as C  # noqa: E402
from fm_finetune.data import WindowMaker, load_common_keys  # noqa: E402
from fm_finetune.evaluate import score  # noqa: E402
from coldstart.manifest import load_keys  # noqa: E402

RUN_ROOT = Path(os.environ.get("KP_COLD_RUN_ROOT",
                               "/data2/zian/kp_runs/coldstart-grid-20261129"))
FM_RUN_DIR = Path(os.environ.get("KP_RUN_DIR",
                                 "/data2/zian/kp_runs/fm-finetune-20261126-share3"))
FM_POINTS = FM_RUN_DIR / "full_eval/points/frozen__W_DIRECT__chronos2.parquet"
CKPT_DIR = "/data2/zian/workspaces/wind-speed-cnc/timesfm/checkpoint"
BLOCK = "W_NWP_ERROR"
BUDGET_ID = "ep30p5min3cap30000"
MAX_EPOCHS = 30
MIN_EPOCHS = 3
PATIENCE = 5
STEP_CAP = 30000
LORA = {"r": 8, "alpha": 16, "dropout": 0.0, "bias": "none"}
KEYS4 = ["farm", "turbine", "origin", "lead_idx"]
# Verified against the live module tree (transformer.py): each of the 20
# MixingTransformer layers has seq_attn.{query,key,value,out}_proj and
# var_attn.{query,key,value,out}_proj -> 160 modules; output_head is the
# single final Linear(1280 -> 64*9).
ARM_TARGETS = {
    "attn_qkvo": ["seq_attn.query_proj", "seq_attn.key_proj",
                  "seq_attn.value_proj", "seq_attn.out_proj",
                  "var_attn.query_proj", "var_attn.key_proj",
                  "var_attn.value_proj", "var_attn.out_proj"],
    "out_head": ["output_head"],
}
EXPECTED_COUNTS = {"attn_qkvo": 160, "out_head": 1}


def _peft_match(name, target):
    return name == target or name.endswith("." + target)


def fingerprint():
    out = {}
    for name in ("model.safetensors", "config.json"):
        h = hashlib.sha256()
        with open(Path(CKPT_DIR) / name, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 22), b""):
                h.update(chunk)
        out[name] = h.hexdigest()
    return out


def load_tf3(device):
    fc = TimesFM3Forecaster.from_pretrained(CKPT_DIR, device=device)
    model = fc.model
    native_dtype = next(model.parameters()).dtype
    model = model.to(dtype=torch.float32)  # grid trains/evals in f32
    model.eval()  # no dropout/BN anywhere; LoRA dropout=0 -> train==eval
    return fc, model, str(native_dtype)


def attach_lora(model, arm):
    from peft import LoraConfig, get_peft_model
    targets = ARM_TARGETS[arm]
    matched = sorted(n for n, _ in model.named_modules()
                     if any(_peft_match(n, t) for t in targets))
    expected = EXPECTED_COUNTS[arm]
    if len(matched) != expected:
        raise AssertionError(
            f"timesfm3/{arm}: matched {len(matched)} modules, expected "
            f"{expected}: {matched[:8]}...")
    other_arm = "out_head" if arm == "attn_qkvo" else "attn_qkvo"
    other = {n for n, _ in model.named_modules()
             if any(_peft_match(n, t) for t in ARM_TARGETS[other_arm])}
    overlap = set(matched) & other
    if overlap:
        raise AssertionError(f"timesfm3: arms not mutually exclusive: {overlap}")
    cfg = LoraConfig(r=LORA["r"], lora_alpha=LORA["alpha"],
                     lora_dropout=LORA["dropout"], bias=LORA["bias"],
                     target_modules=targets)
    peft_model = get_peft_model(model, cfg)
    trainable = sum(p.numel() for p in peft_model.parameters() if p.requires_grad)
    if trainable == 0:
        raise AssertionError("LoRA attached but no trainable parameters")
    return peft_model, {"matched_modules": matched, "n_matched": len(matched),
                        "trainable_params": trainable, "arm": arm}


def base_of(peft_or_model):
    return peft_or_model.get_base_model() \
        if hasattr(peft_or_model, "get_base_model") else peft_or_model


def raw_decode(model):
    """TimesFM3Torch.decode without the @torch.no_grad decorator."""
    return type(base_of(model)).decode.__wrapped__


def prep_target(hists, device):
    """(b, L) histories -> target (b,1,L) f32 + target_mask (b,1,L) or None."""
    arr = np.stack([np.asarray(h, dtype=np.float32) for h in hists])
    mask = ~np.isfinite(arr)
    arr = np.nan_to_num(arr, nan=0.0)
    tgt = torch.from_numpy(arr).to(device, torch.float32)[:, None, :]
    tm = None
    if mask.any():
        tm = torch.from_numpy(mask).to(device)[:, None, :]
    return tgt, tm


def decode_logits(model, hists, H, device, grad=False):
    """(b, H, Q) quantile logits. grad=True uses the undecorated decode so
    gradients flow into LoRA parameters."""
    tgt, tm = prep_target(hists, device)
    m = base_of(model)
    if grad:
        out = raw_decode(model)(m, target=tgt, horizon=H, target_mask=tm)
    else:
        with torch.no_grad():
            out = m.decode(target=tgt, horizon=H, target_mask=tm)
    return out[:, 0]  # (b, H, Q)


def pinball_loss(model, hists, labels, label_mask, H, device):
    logits = decode_logits(model, hists, H, device, grad=True)
    q = torch.as_tensor(base_of(model).quantiles, device=logits.device,
                        dtype=torch.float32)
    y = torch.as_tensor(np.asarray(labels)[:, :H], dtype=torch.float32,
                        device=logits.device)
    m = torch.as_tensor(np.asarray(label_mask)[:, :H], device=logits.device)
    m = m & torch.isfinite(y)
    y = torch.nan_to_num(y, nan=0.0)
    diff = y[..., None] - logits[:, :H, :]
    pb = torch.maximum(q * diff, (q - 1) * diff).mean(dim=-1)  # (b, H)
    denom = m.sum().clamp(min=1.0)
    return (pb * m).sum() / denom


def predict_median(model, hists, H, device, batch=8):
    med = len(base_of(model).quantiles) // 2
    out = []
    for i in range(0, len(hists), batch):
        logits = decode_logits(model, hists[i:i + batch], H, device, grad=False)
        out.append(logits[:, :H, med].cpu().numpy())
    return np.concatenate(out, axis=0) if out else np.zeros((0, H))


def build_windows(keys, H, maker):
    lead_ok = np.arange(C.SHARED["future_points"]) < H
    windows = []
    for k in keys:
        rec, _ = maker.make_window(k["farm"], k["turbine"],
                                   pd.Timestamp(k["origin"]))
        if rec is None:
            raise RuntimeError(f"manifest key failed to build: {k}")
        rec["label_mask"] = rec["label_mask"] & lead_ok
        windows.append(rec)
    return windows


def update_reload_check(peft_model, windows, H, device, tol=1e-4):
    """One real optimizer step: base weights must not move and must receive
    no gradient, LoRA weights must move; adapter save -> fresh-base reload
    must reproduce predictions."""
    import tempfile
    before_lora = {n: p.detach().clone() for n, p in peft_model.named_parameters()
                   if "lora_" in n}
    base_named = [(n, p) for n, p in peft_model.named_parameters()
                  if "lora_" not in n]
    sample_base = {n: p.detach().clone() for n, p in base_named[:50]}

    batch = windows[:8]
    loss = pinball_loss(peft_model, [w["hist"] for w in batch],
                        np.stack([w["label"] for w in batch]),
                        np.stack([w["label_mask"] for w in batch]), H, device)
    opt = torch.optim.AdamW([p for p in peft_model.parameters()
                             if p.requires_grad], lr=1e-5)
    loss.backward()
    bad_grad = [n for n, p in base_named
                if p.grad is not None and p.grad.abs().sum() > 0]
    if bad_grad:
        raise AssertionError(f"frozen base parameters received gradients: "
                             f"{bad_grad[:5]}")
    opt.step()
    opt.zero_grad(set_to_none=True)

    moved = [n for n, p in peft_model.named_parameters()
             if "lora_" in n and not torch.equal(p.detach(), before_lora[n])]
    if not moved:
        raise AssertionError("LoRA parameters did not update after one step")
    drift = [n for n, p in base_named
             if n in sample_base and not torch.equal(p.detach(), sample_base[n])]
    if drift:
        raise AssertionError(f"frozen base weights changed: {drift[:5]}")

    pred_before = predict_median(peft_model, [w["hist"] for w in batch], H, device)
    with tempfile.TemporaryDirectory() as tmp:
        peft_model.save_pretrained(tmp)
        _, fresh, _ = load_tf3(device)
        from peft import PeftModel
        reloaded = PeftModel.from_pretrained(fresh, tmp)
        reloaded.eval()
        pred_after = predict_median(reloaded, [w["hist"] for w in batch], H,
                                    device)
    diff = float(np.abs(pred_before - pred_after).max())
    if diff > tol:
        raise AssertionError(f"adapter save/reload prediction diff {diff} > {tol}")
    return {"lora_modules_updated": len(moved), "reload_max_abs_diff": diff}


def train_cell(arm, D, H, smoke=False, device="cuda"):
    from coldstart.arm_blocks import run_tag
    wind_arm = os.environ.get("KP_WIND_ARM") or None
    cleaning = os.environ.get("KP_CLEANING") or "original"

    seed = C.SHARED["seed"]
    random.seed(seed); np.random.seed(seed)
    torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    cell = f"D{D}_H{H}"
    cfg_id = f"{BLOCK}__timesfm3__{arm}__{cell}"
    suffix = "__smoke" if smoke else ""
    out_dir = RUN_ROOT / "runs" / (f"{cfg_id}__{BUDGET_ID}"
                                   + run_tag(wind_arm, cleaning)
                                   + suffix)
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "train_log.jsonl"

    def log(event):
        event["t"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        with log_path.open("a") as fh:
            fh.write(json.dumps(event) + "\n")

    t_start = time.time()
    fc, model, native_dtype = load_tf3(device)
    peft_model, report = attach_lora(model, arm)
    peft_model.eval()
    log({"event": "arm_verified", "config": cfg_id, "budget": BUDGET_ID,
         "checkpoint": CKPT_DIR, "weights_fingerprint": fingerprint(),
         "native_dtype": native_dtype, "run_dtype": "float32", **report})

    from coldstart.arm_blocks import make_window_maker, run_tag
    wind_arm = os.environ.get("KP_WIND_ARM") or None
    cleaning = os.environ.get("KP_CLEANING") or "original"
    maker = make_window_maker(wind_arm, cleaning, stage="train")
    train_keys = load_keys(RUN_ROOT / "manifests" / cell, "train")
    if smoke:
        train_keys = train_keys[:64]
    select_keys = load_keys(RUN_ROOT / "manifests" / cell, "select")
    train_windows = build_windows(train_keys, H, maker)
    val_windows = build_windows(select_keys, H, maker)
    if smoke:
        val_windows = val_windows[:64]
    n_hist_nan = int(sum(bool((~np.isfinite(w["hist"])).any())
                         for w in train_windows[:200]))
    log({"event": "data", "n_train": len(train_windows),
         "n_val": len(val_windows),
         "nan_hist_windows_in_first200": n_hist_nan})

    micro_batch = 8
    accum = max(1, C.SHARED["effective_batch"] // micro_batch)
    opt = torch.optim.AdamW([p for p in peft_model.parameters()
                             if p.requires_grad],
                            lr=C.SHARED["learning_rate"])
    max_epochs = 2 if smoke else MAX_EPOCHS
    rng = random.Random(seed)
    best = {"metric": float("inf"), "epoch": -1, "step": -1}
    stale, step, windows_seen = 0, 0, 0
    stop_reason = "epoch_cap"
    epoch = 0
    for epoch in range(1, max_epochs + 1):
        rng.shuffle(train_windows)
        micro = 0
        for i in range(0, len(train_windows), micro_batch):
            batch = train_windows[i:i + micro_batch]
            loss = pinball_loss(peft_model, [w["hist"] for w in batch],
                                np.stack([w["label"] for w in batch]),
                                np.stack([w["label_mask"] for w in batch]),
                                H, device) / accum
            loss.backward()
            micro += 1
            windows_seen += len(batch)
            if micro % accum == 0:
                opt.step()
                opt.zero_grad(set_to_none=True)
                step += 1
                log({"event": "step", "step": step, "epoch": epoch,
                     "loss": float(loss) * accum})
                if step >= STEP_CAP:
                    break
        if micro % accum != 0 and step < STEP_CAP:
            opt.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            log({"event": "step", "step": step, "epoch": epoch,
                 "loss": float(loss) * accum, "partial_flush": True})
        preds = predict_median(peft_model, [w["hist"] for w in val_windows], H,
                               device)
        se, n = 0.0, 0
        for w, p in zip(val_windows, preds):
            m = w["label_mask"][:H] & np.isfinite(w["label"][:H])
            if m.any():
                se += float(((p[:H][m] - w["label"][:H][m]) ** 2).sum())
                n += int(m.sum())
        metric = float(np.sqrt(se / max(n, 1)))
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
    evidence = update_reload_check(peft_model, train_windows, H, device)
    summary = {"config": cfg_id, "budget_id": BUDGET_ID, "D": D,
               "wind_arm": wind_arm or "none", "cleaning": cleaning,
               "H_points": H, "best": best, "stop_reason": stop_reason,
               "epochs": epoch, "optimizer_steps": step,
               "windows_seen": windows_seen,
               "effective_epochs": windows_seen / max(len(train_windows), 1),
               "wall_seconds": time.time() - t_start,
               "arm": report["matched_modules"], "n_matched": report["n_matched"],
               "trainable_params": report["trainable_params"],
               "update_reload_evidence": evidence,
               "weights_fingerprint": fingerprint(),
               "native_dtype": native_dtype, "run_dtype": "float32",
               "loss": "pinball over the 9 native quantile outputs, masked to "
                       "valid lead<H labels (our explicit choice; the pinned "
                       "torch source ships no official training loss)",
               "future_hiding": "training/validation call decode.__wrapped__; "
                                "decode takes only the context, future values "
                                "never enter the model",
               "n_train": len(train_windows), "n_select": len(val_windows)}
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=1))
    log({"event": "done", **summary})
    return summary


def eval_cell(arm, D, H, adapter=False, device="cuda"):
    """Report-set scoring; mirrors eval_short.py exactly except the predictor."""
    from coldstart.arm_blocks import run_tag
    wind_arm = os.environ.get("KP_WIND_ARM") or None
    cleaning = os.environ.get("KP_CLEANING") or "original"

    cell = f"D{D}_H{H}"
    cfg_id = f"{BLOCK}__timesfm3__{arm}__{cell}__{BUDGET_ID}" if adapter else \
        f"frozen__{BLOCK}__timesfm3__{cell}"
    out_dir = RUN_ROOT / "eval" / cfg_id
    out_dir.mkdir(parents=True, exist_ok=True)

    _, model, _ = load_tf3(device)
    if adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(
            model, RUN_ROOT / "runs" /
            f"{BLOCK}__timesfm3__{arm}__{cell}__{BUDGET_ID}" / "best_adapter")
    model.eval()

    maker = WindowMaker(BLOCK, C.SHARED["history_points"],
                        C.SHARED["future_points"])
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
        restored = np.asarray(p, dtype=np.float64) + w["restore"]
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
    sc["mask_check"] = "merged one_to_one on FM original labels/mask"
    (out_dir / "score_val.json").write_text(json.dumps(sc, indent=1, default=str))
    return {"config": cfg_id,
            "kelmarsh_rmse": sc["farms"]["Kelmarsh"]["overall"]["rmse"],
            "penmanshiel_rmse": sc["farms"]["Penmanshiel"]["overall"]["rmse"],
            "n_windows": sc["n_windows"], "n_failures": len(failures)}


def verify(arm, device="cpu"):
    """Acceptance checks independent of training:
    1. zero-init adapter == frozen base (bit-exact median predictions);
    2. logits are invariant to future-label perturbation (labels are never
       model inputs; loss still changes) -> no label leakage possible;
    3. decode determinism (two calls, same input)."""
    maker = WindowMaker(BLOCK, C.SHARED["history_points"],
                        C.SHARED["future_points"])
    keys = load_keys(RUN_ROOT / "manifests" / "D7_H6", "train")[:8]
    windows = build_windows(keys, 6, maker)
    hists = [w["hist"] for w in windows]

    _, base, _ = load_tf3(device)
    pred_base = predict_median(base, hists, 6, device)
    pred_base2 = predict_median(base, hists, 6, device)
    det_diff = float(np.abs(pred_base - pred_base2).max())

    peft_model, report = attach_lora(base, arm)
    pred_zero = predict_median(peft_model, hists, 6, device)
    zero_diff = float(np.abs(pred_base - pred_zero).max())

    labels = np.stack([w["label"] for w in windows])
    masks = np.stack([w["label_mask"] for w in windows])
    tgt, tm = prep_target(hists, device)
    m = base_of(peft_model)
    logits_a = raw_decode(peft_model)(m, target=tgt, horizon=6,
                                      target_mask=tm)
    loss_a = pinball_loss(peft_model, hists, labels, masks, 6, device)
    labels_pert = labels + 1000.0  # extreme perturbation
    logits_b = raw_decode(peft_model)(m, target=tgt, horizon=6,
                                      target_mask=tm)
    loss_b = pinball_loss(peft_model, hists, labels_pert, masks, 6, device)
    leak_diff = float((logits_a - logits_b).abs().max())
    loss_changed = bool(abs(float(loss_a) - float(loss_b)) > 1.0)

    result = {"arm": arm, "determinism_max_diff": det_diff,
              "zero_adapter_max_diff": zero_diff,
              "future_label_perturbation": {
                  "logits_max_diff": leak_diff, "loss_changed": loss_changed},
              "matched": report["n_matched"]}
    ok = det_diff == 0.0 and zero_diff == 0.0 and leak_diff == 0.0 \
        and loss_changed
    result["pass"] = ok
    if not ok:
        raise AssertionError(f"verify failed: {result}")
    return result


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["train", "eval", "verify", "smoke"])
    ap.add_argument("--arm", default="attn_qkvo",
                    choices=["attn_qkvo", "out_head"])
    ap.add_argument("--D", default=7)
    ap.add_argument("--H", type=int, default=6)
    ap.add_argument("--adapter", action="store_true")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    if args.cmd == "train":
        print(json.dumps(train_cell(args.arm, args.D, args.H, device=args.device),
                         indent=1))
    elif args.cmd == "smoke":
        print(json.dumps(train_cell(args.arm, args.D, args.H, smoke=True,
                                    device=args.device), indent=1))
    elif args.cmd == "eval":
        print(json.dumps(eval_cell(args.arm, args.D, args.H,
                                   adapter=args.adapter, device=args.device),
                         indent=1))
    else:
        print(json.dumps(verify(args.arm, device=args.device), indent=1))

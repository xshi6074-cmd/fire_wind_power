"""Expansion item 1: per-turbine wind -> power with a differentiable mapping,
power-loss backprop ablation, direct vs residual power arms.

Scientific controls (Codex 18:32 review):
- BOTH arms use the SAME head structure, SAME constraints, SAME inputs; only
  the target differs: direct arm learns p_obs, residual arm learns
  p_obs - base(nwp) and adds the base back. The head is a free piecewise-
  linear map on fixed knots 0:0.5:30 m/s for both arms (no monotonicity on
  either); direct initializes at the D-fit binned-median curve, residual at
  exactly 0, so both start from the same D-fit base prediction.
- The wind predictor must itself encode layout/neighbors before any wake
  claim: the first implementation reuses the October adaptation
  (WindNetSP: site/neighbor GRU + weather MLP + geometry), from scratch per
  D. The FM (chronos2 QKVO) predictor follows the same interface later.
- No future observations as inputs anywhere: inputs are history (<= origin),
  same-origin available NWP (+7h), static geometry/site ids.

Fixed choices (recorded, not tuned):
- loss: L = L_wind_native + LAMBDA * L_power, LAMBDA=1.0 a priori;
  L_power = masked MSE of per-unit power error (p/2050) over valid lead<H.
  Wind loss is retained in all arms.
- ablation: backprop = power loss flows into the wind predictor through
  v_hat; no_backprop = v_hat detached at the head input (head still trains).
- october predictor budget: epoch60patience10 (same as october_sp wind
  cells), AdamW lr 1e-3 (predictor and head), batch 64, seed 42.
- FM predictor budget (when enabled): ep30p5min3cap30000, LoRA lr 1e-5,
  head lr 1e-3.
- selection metric: per-turbine power RMSE (kW) on the within-D select
  subset (masked, lead<H); report set never used for selection.
- scoring: farm total = sum of per-turbine p_hat at (origin, lead),
  complete-farm mask, real capacity normalization, D-fit base reference -
  identical to power routes A/B.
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
sys.path.insert(0, str(CODE_DIR.parents[2] / "wind" / "code"))
from fm_finetune import configs as C  # noqa: E402
from fm_finetune.data import STATIC, STEP_NS, WindowMaker, load_common_keys  # noqa: E402
from coldstart.manifest import load_keys  # noqa: E402
from coldstart.power_route import RATED, apply_map, fit_power_map, score_farm  # noqa: E402

RUN_ROOT = Path(os.environ.get("KP_COLD_RUN_ROOT",
                               "/data2/zian/kp_runs/coldstart-grid-20261129"))
FM_RUN_DIR = Path(os.environ.get("KP_RUN_DIR",
                                 "/data2/zian/kp_runs/fm-finetune-20261126-share3"))
FIX1_VAL = Path("/data2/zian/kp_runs/october-supplement-fix1-20261128/windows_val.npz")
BLOCK = "W_NWP_ERROR"
OCT_BUDGET = "epoch60patience10"
FM_BUDGET = "ep30p5min3cap30000"
LAMBDA = 1.0
HEAD_LR = 1e-3
KNOTS = np.arange(0.0, 30.0 + 0.5, 0.5)  # 61 knots
N_KNOTS = len(KNOTS)
TURBINES = [(f, t) for f in STATIC for t in STATIC[f]["turbines"]]
TIDX = {t: i for i, (_, t) in enumerate(TURBINES)}


def init_curves(mapping):
    """(20, 61) initial curve values from the D-fit mapping."""
    ys = np.zeros((len(TURBINES), N_KNOTS))
    for t, i in TIDX.items():
        ys[i] = np.interp(KNOTS, mapping[t]["x"], mapping[t]["y"],
                          left=mapping[t]["y"][0], right=mapping[t]["y"][-1])
    return ys


class DiffMap(torch.nn.Module):
    """Per-turbine differentiable wind->power map on fixed knots.

    Identical free-PWL structure for both arms (Codex 18:32: constraint
    asymmetry would confound the direct/residual comparison):
    - direct: init = D-fit curve; predicts power, target p_obs.
    - residual: init = 0; predicts correction, target p_obs - base(nwp),
      base added back outside.
    """

    def __init__(self, mode, ys_init):
        super().__init__()
        assert mode in ("direct", "residual")
        self.mode = mode
        init = ys_init if mode == "direct" else np.zeros_like(ys_init)
        self.vals = torch.nn.Parameter(torch.tensor(init, dtype=torch.float32))

    def forward(self, v, tidx):
        """v (b, H) wind m/s, tidx (b,) -> power kW (b, H).

        Index safety (2026-11-29 fix, CUDA ScatterGatherKernel OOB):
        float32 rounds 60 - 1e-6 to exactly 60.0, so the old
        clamp(0, N_KNOTS-1-1e-6) still produced idx=60 and idx+1=61 (OOB)
        for any v >= 30 m/s. Now the INTEGER index is clamped to
        [0, N_KNOTS-2] and frac to [0, 1], so v >= 30 lands exactly on the
        last endpoint (frac=1). Inputs are NOT silently sanitized here:
        train/validation/scoring entry points assert prediction finiteness
        and raise with diagnostics, so a genuinely non-finite prediction can
        never be scored as valid 0 power."""
        pos = v / 0.5
        idx = pos.floor().long().clamp(0, N_KNOTS - 2)
        frac = (pos - idx.float()).clamp(0.0, 1.0)
        y = self.vals[tidx]  # (b, 61)
        y0 = torch.gather(y, 1, idx)
        y1 = torch.gather(y, 1, idx + 1)
        return y0 * (1 - frac) + y1 * frac


def power_labels(maker, turbine, origin, H, fp):
    """p_obs/p_mask for one (turbine, origin); base from the D-fit mapping
    on the NWP prior is added by the caller."""
    sc = maker.scada(turbine)
    origin_ns = int(pd.Timestamp(origin).value)
    fut_times = origin_ns + (1 + np.arange(fp)) * STEP_NS
    ns, pw = sc["ns"], sc["power"]
    idx = (fut_times - ns[0]) // STEP_NS
    ok = (idx >= 0) & (idx < len(ns))
    p_obs = np.full(fp, np.nan)
    p_obs[ok] = pw[idx[ok]]
    aligned = ok & (ns[np.clip(idx, 0, len(ns) - 1)] == fut_times)
    p_obs = np.where(aligned, p_obs, np.nan)
    lead_ok = np.arange(fp) < H
    return p_obs, np.isfinite(p_obs) & lead_ok


# ---------------------------------------------------------------------------
# October-adapter predictor (first implementation; encodes layout/neighbors)
# ---------------------------------------------------------------------------

def oct_augment(records, mapping, H, maker):
    """Add power labels/base to October-style tensors; drops records whose
    NWP prior is unavailable (power base undefined)."""
    out, dropped = [], 0
    fp = records[0]["y"].shape[0]
    for r in records:
        p_obs, p_mask = power_labels(maker, r["turbine"], r["origin"], H, fp)
        prior = np.asarray(r["grid_prior"], dtype=np.float64)
        if not np.isfinite(prior).all() or not prior.any():
            dropped += 1
            continue
        r = dict(r)
        r["p_obs"] = p_obs.astype(np.float32)
        r["p_mask"] = p_mask
        r["base_pow"] = apply_map(mapping[r["turbine"]], prior).astype(np.float32)
        r["tidx"] = TIDX[r["turbine"]]
        out.append(r)
    return out, dropped


def oct_cell(target, bp, D, H, smoke=False, device="cuda"):
    from october_supplement.dataset import STATIC as OCT_STATIC  # noqa
    from october_supplement.train_eval import apply_stats, farm_batches, to_batch
    from october_supplement.model import WindNetSP
    from wind_forecast.losses import wind_loss
    from coldstart.oct_cold import build_d_tensors

    mode = "direct" if target == "power_direct" else "residual"
    do_bp = bp == "backprop"
    cell_id = f"exp1__{target}__{bp}__D{D}_H{H}"
    suffix = "__smoke" if smoke else ""
    run_dir = RUN_ROOT / "runs" / f"{cell_id}{suffix}"
    out_dir = RUN_ROOT / "eval" / f"{cell_id}{suffix}"
    run_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    torch.manual_seed(42); np.random.seed(42); random.seed(42)

    mapping = fit_power_map(D)
    fp = 144
    maker = WindowMaker("W_DIRECT", C.SHARED["history_points"],
                        C.SHARED["future_points"])
    train_raw = list(build_d_tensors(D, H))
    stats_path = RUN_ROOT / "manifests" / f"D{D}_H{H}" / "stats.json"
    stats = json.loads(stats_path.read_text())
    # selection tensors: same construction as oct_cold.train_oct
    sel_raw = _oct_select_tensors(D, H)
    train, dropped_tr = oct_augment(train_raw, mapping, H, maker)
    sel, dropped_sel = oct_augment(sel_raw, mapping, H, maker)
    train = apply_stats(train, stats)
    sel = apply_stats(sel, stats)
    if smoke:
        train, sel = train[:64], sel[:64]

    model = WindNetSP(n_sites=20).to(device)
    head = DiffMap(mode, init_curves(mapping)).to(device)
    params = list(model.parameters()) + list(head.parameters())
    opt = torch.optim.AdamW(params, lr=1e-3)
    lead_ok = torch.as_tensor(np.arange(fp) < H, device=device)
    log_path = run_dir / "train_log.jsonl"

    def log(event):
        event["t"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        with log_path.open("a") as fh:
            fh.write(json.dumps(event) + "\n")

    log({"event": "cell", "id": cell_id, "predictor": "october_sp",
         "budget": OCT_BUDGET, "lambda": LAMBDA,
         "n_train": len(train), "n_select": len(sel),
         "dropped_no_prior": [dropped_tr, dropped_sel]})

    def power_loss_of(b, p_hat):
        pm = b["p_mask"][:, :H] if b["p_mask"].dtype == torch.bool else \
            b["p_mask"][:, :H].bool()
        denom = pm.sum().clamp(min=1)
        # p_obs is already NaN->0 filled at batch construction (mask carries
        # validity); NaN * 0 would otherwise poison the loss and every
        # downstream parameter (the 2026-11-29 CUDA OOB root cause)
        return ((((p_hat - b["p_obs"][:, :H]) / RATED) ** 2)
                * pm).sum() / denom

    def head_forward(b, v_hat):
        if not torch.isfinite(v_hat).all():
            recs = b["_records"]
            raise RuntimeError(
                f"non-finite wind prediction at head input: "
                f"{[(r['farm'], r['turbine'], str(r['origin'])) for r in recs]}")
        tidx = torch.as_tensor([r["tidx"] for r in b["_records"]],
                               device=device)
        v_in = v_hat if do_bp else v_hat.detach()
        p_map = head(v_in[:, :H], tidx)
        if mode == "residual":
            return b["base_pow"][:, :H] + p_map
        return p_map

    def to_batch_aug(records, inds):
        b = to_batch(records, inds, device)
        # NaN->0 fill at construction; p_mask carries validity (NaN * 0 = NaN
        # otherwise, the 2026-11-29 root cause)
        b["p_obs"] = torch.nan_to_num(torch.as_tensor(
            np.stack([records[i]["p_obs"] for i in inds]),
            dtype=torch.float32, device=device), nan=0.0)
        b["p_mask"] = torch.as_tensor(
            np.stack([records[i]["p_mask"] for i in inds]), device=device)
        b["base_pow"] = torch.nan_to_num(torch.as_tensor(
            np.stack([records[i]["base_pow"] for i in inds]),
            dtype=torch.float32, device=device), nan=0.0)
        b["_records"] = [records[i] for i in inds]
        return b

    best, stale, best_state, best_head, history = float("inf"), 0, None, None, []
    epochs = 2 if smoke else 60
    epoch = 0
    for epoch in range(1, epochs + 1):
        model.train(); head.train()
        order = np.random.permutation(len(train))
        batches = farm_batches(train, order, 64)
        np.random.shuffle(batches)
        for inds in batches:
            b = to_batch_aug(train, inds)
            mask = b["mask"] & lead_ok
            if not int(mask.sum()):
                continue
            v_hat = model.predict_speed(b)
            wl = wind_loss(v_hat, b["y"], mask, 1.0)
            p_hat = head_forward(b, v_hat)
            pl = power_loss_of(b, p_hat)
            loss = wl + LAMBDA * pl
            if not torch.isfinite(loss):
                recs = b["_records"]
                raise RuntimeError(
                    f"non-finite loss at epoch {epoch}: wind={float(wl)} "
                    f"power={float(pl)}; batch origins/turbines="
                    f"{[(r['farm'], r['turbine'], str(r['origin'])) for r in recs]}; "
                    f"v_hat finite={bool(torch.isfinite(v_hat).all())} "
                    f"y NaN={int((~torch.isfinite(b['y'])).sum())} "
                    f"mask sum={int(mask.sum())}")
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
        model.eval(); head.eval()
        se, n = 0.0, 0
        with torch.no_grad():
            for inds in farm_batches(sel, range(len(sel)), 256):
                b = to_batch_aug(sel, inds)
                v_hat = model.predict_speed(b)
                p_hat = head_forward(b, v_hat)
                pm = b["p_mask"][:, :H]
                se += float((((p_hat - b["p_obs"][:, :H]) ** 2) * pm).sum())
                n += int(pm.sum())
        val_rmse = float(np.sqrt(se / max(n, 1)))
        history.append({"epoch": epoch, "val_power_rmse_kw": val_rmse})
        log({"event": "eval", "epoch": epoch, "power_rmse_kw": val_rmse})
        if val_rmse < best - 1e-5:
            best, stale = val_rmse, 0
            best_state = {k: v.detach().cpu().clone()
                          for k, v in model.state_dict().items()}
            best_head = {k: v.detach().cpu().clone()
                         for k, v in head.state_dict().items()}
            best_epoch = epoch
        else:
            stale += 1
        if stale >= 10:
            break
    model.load_state_dict(best_state)
    head.load_state_dict(best_head)
    torch.save({"state_dict": best_state, "head": best_head, "seed": 42,
                "D": D, "H_points": H, "best_epoch": best_epoch,
                "best_val_power_rmse_kw": best, "history": history},
               run_dir / "model.pt")

    # ---- report-set evaluation ----
    val_raw = list(np.load(FIX1_VAL, allow_pickle=True)["records"])
    val, dropped_val = oct_augment(val_raw, mapping, H, maker)
    val = apply_stats(val, stats)
    if smoke:
        # farm-complete smoke subset: whole origins (all turbines), else the
        # complete-farm mask can never pass
        by_farm = {}
        for i, r in enumerate(val):
            by_farm.setdefault(r["farm"], {}).setdefault(
                pd.Timestamp(r["origin"]), []).append(i)
        keep = []
        for f, om in by_farm.items():
            for o in sorted(om)[:8]:
                keep += om[o]
        val = [val[i] for i in keep]
    model.eval(); head.eval()
    per_t = {}
    with torch.no_grad():
        for inds in farm_batches(val, range(len(val)), 512):
            b = to_batch_aug(val, inds)
            v_hat = model.predict_speed(b)
            p_hat = head_forward(b, v_hat).cpu().numpy()
            for k, i in enumerate(inds):
                r = val[i]
                for j in range(H):
                    per_t[(r["farm"], pd.Timestamp(r["origin"]), j,
                           r["turbine"])] = float(p_hat[k, j])
    sc_out = farm_score(per_t, H=H, cell_id=cell_id)
    sc_out["coverage"]["dropped_no_prior_val"] = dropped_val
    (out_dir / "score_val.json").write_text(json.dumps(sc_out, indent=1,
                                                       default=str))
    summary = {"config": cell_id, "predictor": "october_sp", "target": target,
               "backprop": do_bp, "budget_id": OCT_BUDGET, "D": D,
               "H_points": H, "lambda": LAMBDA,
               "head": "free PWL (both arms identical structure/constraint); "
                       "direct init=D-fit curve, residual init=0",
               "best_epoch": best_epoch, "best_val_power_rmse_kw": best,
               "epochs": epoch, "n_train": len(train), "n_select": len(sel),
               "wall_seconds": time.time() - t0}
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=1))
    return {"config": cell_id, "kelmarsh": sc_out["farms"].get("Kelmarsh"),
            "penmanshiel": sc_out["farms"].get("Penmanshiel")}


def _oct_select_tensors(D, H):
    """Selection tensors built exactly like oct_cold.train_oct's sel block."""
    from october_supplement.dataset import (FUT, SITE_ID, STATIC as OSTATIC,
                                            calendar_features, compute_stats,
                                            ensure_target_first,
                                            geometry_matrix,
                                            station_history, target_order,
                                            turbine_coords, weather_for_origin)
    maker = WindowMaker("W_DIRECT", C.SHARED["history_points"],
                        C.SHARED["future_points"])
    coords = turbine_coords()
    sel = []
    for k in load_keys(RUN_ROOT / "manifests" / f"D{D}_H{H}", "select"):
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
                    "ids": np.array([SITE_ID[OSTATIC[farm]["turbines"][j]]
                                     for j in order], dtype=np.int64),
                    "grid_prior": prior.astype(np.float32),
                    "y": rec["label"].astype(np.float32),
                    "mask": rec["label_mask"].astype(bool)})
    return sel


def farm_score(per_t, H, cell_id):
    """per_t: (farm, origin, lead, turbine) -> p_hat kW. Truth from SCADA;
    complete-farm mask; real capacity; D-fit base reference not recomputed
    here (route A/B already report it)."""
    maker = WindowMaker("W_DIRECT", 432, 144)
    rows, coverage = [], {"total": 0, "complete": 0}
    farms_origins = {}
    for (farm, origin, j, t) in per_t:
        farms_origins.setdefault(farm, set()).add(origin)
    for farm, origins in farms_origins.items():
        turbines = STATIC[farm]["turbines"]
        sc = {t: maker.scada(t) for t in turbines}
        for origin in sorted(origins):
            origin_ns = int(pd.Timestamp(origin).value)
            for j in range(H):
                tns = origin_ns + (j + 1) * STEP_NS
                truth, phat, complete = {}, {}, True
                for t in turbines:
                    ns = sc[t]["ns"]
                    i = int((tns - ns[0]) // STEP_NS)
                    v = sc[t]["power"][i] if 0 <= i < len(ns) else np.nan
                    if not (np.isfinite(v)
                            and ns[min(max(i, 0), len(ns) - 1)] == tns):
                        complete = False
                    truth[t] = v
                    phat[t] = per_t.get((farm, origin, j, t), np.nan)
                coverage["total"] += 1
                if complete and all(np.isfinite(list(phat.values()))):
                    coverage["complete"] += 1
                    rows.append({"farm": farm, "origin": origin, "lead_idx": j,
                                 "pred_total": float(sum(phat.values())),
                                 "label_total": float(sum(truth.values()))})
    df = pd.DataFrame(rows)
    if df.empty:
        raise RuntimeError(f"farm_score: no complete-farm rows; coverage="
                           f"{coverage} (check smoke subset completeness)")
    sc_out = score_farm(df, cell_id, None, H)
    sc_out["coverage"] = coverage
    sc_out["n_failures"] = coverage["total"] - coverage["complete"]
    return sc_out


def grad_probe(device="cpu", predictor="october"):
    """Ablation gate: power loss only -> predictor params get nonzero grad in
    the backprop arm, exactly zero in the no_backprop arm (head always gets
    gradient)."""
    from october_supplement.train_eval import apply_stats, to_batch
    from october_supplement.model import WindNetSP
    from coldstart.oct_cold import build_d_tensors
    mapping = fit_power_map(7)
    stats = json.loads((RUN_ROOT / "manifests" / "D7_H6" / "stats.json")
                       .read_text())
    maker = WindowMaker("W_DIRECT", C.SHARED["history_points"],
                        C.SHARED["future_points"])
    raw = list(build_d_tensors(7, 6))[:8]
    recs, _ = oct_augment(raw, mapping, 6, maker)
    recs = apply_stats(recs, stats)
    out = {}
    for bp in (True, False):
        torch.manual_seed(42)
        model = WindNetSP(n_sites=20).to(device)
        head = DiffMap("direct", init_curves(mapping)).to(device)
        b = to_batch(recs, list(range(len(recs))), device)
        b["p_obs"] = torch.nan_to_num(torch.as_tensor(
            np.stack([r["p_obs"] for r in recs]),
            dtype=torch.float32, device=device), nan=0.0)
        b["p_mask"] = torch.as_tensor(np.stack([r["p_mask"] for r in recs]),
                                      device=device)
        b["base_pow"] = torch.nan_to_num(torch.as_tensor(
            np.stack([r["base_pow"] for r in recs]),
            dtype=torch.float32, device=device), nan=0.0)
        b["_records"] = recs
        v_hat = model.predict_speed(b)
        v_in = v_hat if bp else v_hat.detach()
        p_hat = head(v_in[:, :6],
                     torch.as_tensor([r["tidx"] for r in recs], device=device))
        pm = b["p_mask"][:, :6]
        pl = ((((p_hat - b["p_obs"][:, :6]) / RATED) ** 2) * pm).sum() \
            / pm.sum().clamp(min=1)
        pl.backward()
        g_pred = sum(float(p.grad.abs().sum()) for p in model.parameters()
                     if p.grad is not None)
        g_head = sum(float(p.grad.abs().sum()) for p in head.parameters()
                     if p.grad is not None)
        out["backprop" if bp else "no_backprop"] = {
            "predictor_grad_sum": g_pred, "head_grad_sum": g_head}
    ok = out["backprop"]["predictor_grad_sum"] > 0 and \
        out["no_backprop"]["predictor_grad_sum"] == 0.0 and \
        out["backprop"]["head_grad_sum"] > 0 and \
        out["no_backprop"]["head_grad_sum"] > 0
    out["pass"] = ok
    if not ok:
        raise AssertionError(f"grad probe failed: {out}")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["cell", "probe"])
    ap.add_argument("--target", default="power_direct",
                    choices=["power_direct", "power_residual"])
    ap.add_argument("--bp", default="backprop",
                    choices=["backprop", "no_backprop"])
    ap.add_argument("--D", type=int, default=7)
    ap.add_argument("--H", type=int, default=6)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    if args.cmd == "probe":
        print(json.dumps(grad_probe(device=args.device), indent=1))
    else:
        print(json.dumps(oct_cell(args.target, args.bp, args.D, args.H,
                                  smoke=args.smoke, device=args.device),
                         indent=1, default=str))

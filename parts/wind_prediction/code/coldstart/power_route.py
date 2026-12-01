"""Farm-total power routes for the cold-start grid.

Route A: per-turbine wind->power mapping fitted ONLY on the D-day SCADA
observations (binned median curve, piecewise-linear interpolation, clipped
to [0, rated]); applied per turbine to that cell's wind predictions and
summed to the farm total. Route B base uses the same D-fit mapping on NWP
wind (never fit outside D).

Truth: farm total = sum of per-turbine observed power at valid_time; a point
is scored only when EVERY turbine of the farm has finite truth (complete-farm
mask; coverage reported separately) - missing turbines are never filled as 0.
nRMSE uses the real farm capacity (K=6x2050, P=14x2050 kW). Scoring compares
against the D-fit base total (NWP wind -> mapping -> sum) as reference.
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
from fm_finetune.data import STATIC, STEP_NS, WindowMaker  # noqa: E402
from coldstart.manifest import origin_bounds  # noqa: E402

RUN_ROOT = Path(os.environ.get("KP_COLD_RUN_ROOT",
                               "/data2/zian/kp_runs/coldstart-grid-20261129"))
FM_RUN_DIR = Path(os.environ.get("KP_RUN_DIR",
                                 "/data2/zian/kp_runs/fm-finetune-20261126-share3"))
BUDGET_ID = "ep30p5min3cap30000"
RATED = 2050.0
KEYS4 = ["farm", "turbine", "origin", "lead_idx"]
BIN_W = 0.5


def wind_points_path(model, D, H):
    from coldstart.dispatch import eval_dir
    frozen = model.endswith("_frozen")
    cell = {"kind": "eval", "base": model.split("_")[0],
            "D": 7 if frozen else D, "H": H,
            "arm": "attn_qkvo", "adapter": not frozen}
    if model == "october_sp":
        cell["base"] = "october_sp"
    if os.environ.get("KP_WIND_ARM"):
        cell["wind_arm"] = os.environ["KP_WIND_ARM"]
    if os.environ.get("KP_CLEANING"):
        cell["cleaning"] = os.environ["KP_CLEANING"]
    return eval_dir(cell) / "points_val.parquet"


def _wind_points_path_main(model, D, H):
    if model == "chronos2_frozen":
        return RUN_ROOT / "eval" / f"frozen__W_NWP_ERROR__chronos2__D7_H{H}" / \
            "points_val.parquet"
    if model == "timesfm25_frozen":
        return RUN_ROOT / "eval" / f"frozen__W_NWP_ERROR__timesfm25__D7_H{H}" / \
            "points_val.parquet"
    if model == "october_sp":
        return RUN_ROOT / "eval" / f"october_sp__D{D}_H{H}" / "points_val.parquet"
    base = model.split("_")[0]  # chronos2/timesfm25 lora
    return RUN_ROOT / "eval" / \
        f"W_NWP_ERROR__{base}__attn_qkvo__D{D}_H{H}__{BUDGET_ID}" / \
        "points_val.parquet"


def fit_power_map(D, H=None):
    """Per-turbine wind->power curve fitted on D-window SCADA STRICTLY
    BEFORE the selection window (leakage fix 2026-12-01: the old fit used
    [d_start, Sep1) which includes the selection window's labels - D内
    selection contamination for every consumer of the mapping). fit_end =
    select_from(D, H); with H=None (legacy callers on the finished old
    grid) the old behaviour is kept but under a DIFFERENT cache key so old
    artifacts are never silently reinterpreted. Cache key carries
    segment/H/fit-end/version."""
    from coldstart.manifest import SELECT_HOURS
    if H is None:
        fit_end = pd.Timestamp("2023-09-01 00:00", tz="UTC")
        tag = "legacyDonly"
    else:
        _, _, hi = origin_bounds(int(D), int(H))
        fit_end = hi - pd.Timedelta(hours=SELECT_HOURS)
        tag = f"H{H}_fitend{fit_end.strftime('%Y%m%d%H%M')}_v2"
    cache = RUN_ROOT / "manifests" / f"power_map_D{D}_{tag}.json"
    if cache.exists():
        return json.loads(cache.read_text())
    maker = WindowMaker("W_DIRECT", 432, 144)
    d_start, _, _ = origin_bounds(int(D), 6)
    lo_ns = int(d_start.value)
    hi_ns = int(fit_end.value)
    out = {}
    for farm in STATIC:
        for t in STATIC[farm]["turbines"]:
            sc = maker.scada(t)
            sel = (sc["ns"] >= lo_ns) & (sc["ns"] < hi_ns)
            wind = sc["wind"][sel]
            power = sc["power"][sel]
            ok = np.isfinite(wind) & np.isfinite(power) & (wind >= 0) & (power >= 0)
            wind, power = wind[ok], power[ok]
            if len(wind) < 100:
                raise RuntimeError(f"insufficient D{D} SCADA pairs for {t}: {len(wind)}")
            idx = np.clip((wind / BIN_W).astype(int), 0, 60)
            med = pd.Series(power).groupby(idx).median()
            xs = med.index.to_numpy() * BIN_W + BIN_W / 2
            ys = med.to_numpy()
            out[t] = {"x": xs.tolist(), "y": ys.tolist(), "n_pairs": int(len(wind))}
    cache.write_text(json.dumps(out))
    return out


def apply_map(curve, wind):
    x = np.asarray(curve["x"]); y = np.asarray(curve["y"])
    p = np.interp(wind, x, y, left=y[0], right=y[-1])
    return np.clip(p, 0.0, RATED)


def route_A(model, D, H):
    from coldstart.arm_blocks import run_tag
    wind_arm = os.environ.get("KP_WIND_ARM")
    cleaning = os.environ.get("KP_CLEANING") or "original"
    _was = run_tag(wind_arm, cleaning)
    out_dir = RUN_ROOT / "eval" / f"powerA__{model}__D{D}_H{H}{_was}"
    out_dir.mkdir(parents=True, exist_ok=True)
    pts = pd.read_parquet(wind_points_path(model, D, H))
    pts["origin"] = pd.to_datetime(pts["origin"]).dt.tz_convert("UTC")
    # v2 fit (leakage fix): arms always use the H-aware cutoff; the clean
    # arm fits on its own cleaned D data. Legacy mainline route_A (old
    # finished grid) is untouched above.
    _cl = os.environ.get("KP_CLEANING") or (
        wind_arm if wind_arm in ("causal", "clean") else None)
    if wind_arm or _cl or os.environ.get("KP_POWER_V2_FIT") == "1":
        mapping = fit_power_map_seg(D, H=H, clean=_cl or False)
    else:
        mapping = fit_power_map(D)
    maker = WindowMaker("W_DIRECT", 432, 144)
    rows, coverage = [], {"total": 0, "complete": 0}
    for farm in STATIC:
        turbines = STATIC[farm]["turbines"]
        sc = {t: maker.scada(t) for t in turbines}
        farm_pts = pts[pts["farm"] == farm]
        for origin, og in farm_pts.groupby("origin"):
            origin_ns = int(origin.value)
            for lead in range(H):
                tns = origin_ns + (lead + 1) * STEP_NS
                truth, pred_p = {}, {}
                complete = True
                for t in turbines:
                    i = int((tns - sc[t]["ns"][0]) // STEP_NS)
                    arr = sc[t]["power"]
                    v = arr[i] if 0 <= i < len(arr) else np.nan
                    if not np.isfinite(v):
                        complete = False
                    truth[t] = v
                    w = og[(og["turbine"] == t) & (og["lead_idx"] == lead)]["pred"]
                    pred_p[t] = apply_map(mapping[t], float(w.iloc[0])) if len(w) else np.nan
                coverage["total"] += 1
                if complete:
                    coverage["complete"] += 1
                    rows.append({"farm": farm, "origin": origin, "lead_idx": lead,
                                 "pred_total": float(sum(pred_p.values())),
                                 "label_total": float(sum(truth.values()))})
    df = pd.DataFrame(rows)
    df.to_parquet(out_dir / "points_power.parquet", index=False)
    sc_out = score_farm(df, f"powerA__{model}__D{D}_H{H}", D, H)
    sc_out["coverage"] = coverage
    (out_dir / "score_val.json").write_text(json.dumps(sc_out, indent=1, default=str))
    return sc_out


def score_farm(df, cfg_id, D, H):
    farms = {}
    for farm, fg in df.groupby("farm"):
        cap = len(STATIC[farm]["turbines"]) * RATED
        err = fg["pred_total"] - fg["label_total"]
        farms[farm] = {"rmse": float(np.sqrt(np.mean(err ** 2))),
                       "mae": float(np.mean(np.abs(err))),
                       "nrmse": float(np.sqrt(np.mean(err ** 2)) / cap),
                       "n_points": int(len(fg)), "capacity_kw": cap}
    n_windows = int(df[["farm", "origin"]].drop_duplicates().shape[0])
    return {"config": cfg_id, "D": D, "H_points": H, "farms": farms,
            "n_windows": n_windows, "n_failures": 0, "target": "farm_total_power_kw"}


# ---------------------------------------------------------------------------
# Route B: direct farm-total power (residual around the D-fit NWP base)
#
# Series: per farm, resid(t) = observed farm-total power - base_total(t),
# where base_total(t) = sum over turbines of the D-fit binned-median mapping
# applied to the NWP wind available for that timestamp (same-origin runs,
# +7h rule; history uses the same-origin available runs, exactly like the
# wind W_NWP_ERROR block). The mapping is fitted on D-day SCADA only
# (fit_power_map). Everything the model learns comes from D-day residual
# labels; the report set is never used for fitting or selection.
#
# Model states: chronos2/timesfm25 frozen or attn_qkvo LoRA (native losses,
# same budget ep30p5min3cap30000 as the wind cells), october_sp = small
# from-scratch GRU+MLP on the residual series (fixed config, budget
# epoch60patience10, recorded separately). Frozen states skip training.
# ---------------------------------------------------------------------------

def powerB_window(maker, mapping, farm, origin_ns, H, clean_masks=None,
                  power_override=None):
    """One farm-level window. Returns (rec, None) or (None, reason).

    rec: hist (432,) resid history, label144/label_mask144 (144,; valid only
    lead<H and complete-farm), base_fut (144,), obs_fut (144,) with NaN where
    incomplete. History requires every turbine finite at every one of the 432
    timestamps (same strictness as the wind cells' history rule)."""
    bundle = maker.nwp_for_origin(farm, origin_ns)
    if bundle is None:
        return None, "nwp_missing"
    turbines = STATIC[farm]["turbines"]
    sc = {t: maker.scada(t) for t in turbines}
    base_hist = np.zeros(432)
    for t in turbines:
        base_hist += apply_map(mapping[t], bundle["hist"])
    base_fut = np.zeros(144)
    for t in turbines:
        base_fut += apply_map(mapping[t], bundle["future"])

    def farm_total(times_ns, override=None):
        total = np.zeros(len(times_ns))
        complete = np.ones(len(times_ns), dtype=bool)
        for t in turbines:
            ns = sc[t]["ns"]
            pw = override[t] if override is not None else sc[t]["power"]
            idx = (times_ns - ns[0]) // STEP_NS
            ok = (idx >= 0) & (idx < len(ns))
            v = np.full(len(times_ns), np.nan)
            v[ok] = pw[idx[ok]]
            # guard against grid misalignment
            aligned = ok & (ns[np.clip(idx, 0, len(ns) - 1)] == times_ns)
            v = np.where(aligned, v, np.nan)
            total += np.nan_to_num(v, nan=0.0)
            complete &= np.isfinite(v)
        return total, complete

    hist_times = origin_ns - (431 - np.arange(432)) * STEP_NS
    fut_times = origin_ns + (1 + np.arange(144)) * STEP_NS
    obs_hist, hist_ok = farm_total(hist_times)
    if not hist_ok.all():
        return None, "history_incomplete"
    obs_fut, fut_ok = farm_total(fut_times)
    # teammate cleaning: TRAIN targets use the repo-finalise power
    # (hard-mask + clip); report truth (label_total below) stays raw
    obs_fut_train = obs_fut if power_override is None else         farm_total(fut_times, power_override)[0]
    label = np.where(fut_ok, obs_fut_train - base_fut, 0.0)
    label_mask = fut_ok.copy()
    label_mask[H:] = False  # task horizon: only lead<H is a label
    if clean_masks is not None:
        # cleaning arm TRAIN/SELECT stage: a lead is trainable only when
        # every turbine is power-valid there (causal hard rules). Report
        # evaluation never passes clean_masks (original truth population).
        ok_all = np.ones(144, dtype=bool)
        for t in STATIC[farm]["turbines"]:
            m = clean_masks[t]
            ns = m["_ns"]
            idx = (fut_times - ns[0]) // STEP_NS
            ok = (idx >= 0) & (idx < len(ns))
            v = np.zeros(144, dtype=bool)
            v[ok] = m["power_ok"][idx[ok]]
            ok_all &= v & (ns[np.clip(idx, 0, len(ns) - 1)] == fut_times)
        label_mask &= ok_all
    return {"farm": farm, "origin": pd.Timestamp(origin_ns), "H": H,
            "hist": (obs_hist - base_hist).astype(np.float64),
            "label": label.astype(np.float64), "label_mask": label_mask,
            "base_fut": base_fut, "obs_fut": obs_fut,
            "fut_complete": fut_ok}, None


def fit_power_map_seg(seg, H=144, clean=False):
    """clean: False|'teammate'|'causal' (True == 'causal' legacy)."""
    if clean is True:
        clean = "causal"
    """Segment-aware D-fit mapping (v2 fit_end). clean=True additionally
    filters samples by the causal cleaning masks (power_ok & wind_ok) -
    used by the cleaning arm; cache key carries the arm tag."""
    if str(seg).isdigit() and not clean:
        return fit_power_map(int(seg), H=H)
    if str(seg).isdigit() and clean:
        from coldstart.cleaning import masks_for
        from coldstart.manifest import SELECT_HOURS, origin_bounds
        _, _, hi = origin_bounds(int(seg), int(H))
        fit_end = hi - pd.Timedelta(hours=SELECT_HOURS)
        cache = RUN_ROOT / "manifests" / (
            f"power_map_D{seg}_H{H}_{clean}_"
            f"fitend{fit_end.strftime('%Y%m%d%H%M')}_v2.json")
        if cache.exists():
            return json.loads(cache.read_text())
        maker = WindowMaker("W_DIRECT", 432, 144)
        d_start, _, _ = origin_bounds(int(seg), 6)
        lo_ns, hi_ns = int(d_start.value), int(fit_end.value)
        out = {}
        for farm in STATIC:
            for t in STATIC[farm]["turbines"]:
                sc = maker.scada(t)
                m = masks_for(clean, sc["ns"], sc["wind"], sc["power"],
                              sc.get("had_raw_row",
                                     np.isfinite(sc["wind"])),
                              available=sc.get("available"), turbine_id=t)
                sel = (sc["ns"] >= lo_ns) & (sc["ns"] < hi_ns) & \
                    m["power_ok"] & m["wind_ok"]
                wind = sc["wind"][sel]
                power = (m.get("power_target", sc["power"]))[sel]                     if clean == "teammate" else sc["power"][sel]
                ok = np.isfinite(wind) & np.isfinite(power) & \
                    (wind >= 0) & (power >= 0)
                wind, power = wind[ok], power[ok]
                if len(wind) < 100:
                    raise RuntimeError(
                        f"insufficient cleaned pairs for {t}: {len(wind)}")
                idx = np.clip((wind / BIN_W).astype(int), 0, 60)
                med = pd.Series(power).groupby(idx).median()
                xs = med.index.to_numpy() * BIN_W + BIN_W / 2
                out[t] = {"x": xs.tolist(), "y": med.to_numpy().tolist(),
                          "n_pairs": int(len(wind)),
                          "clean_fit": True}
        cache.write_text(json.dumps(out))
        return out
    if str(seg).isdigit():
        return fit_power_map(int(seg), H=H)
    from coldstart.manifest import SELECT_HOURS
    fit_end = pd.Timestamp("2023-09-01 00:00", tz="UTC") - \
        pd.Timedelta(minutes=10 * int(H)) - pd.Timedelta(hours=SELECT_HOURS)
    cache = RUN_ROOT / "manifests" / \
        f"power_map_FULL_H{H}_fitend{fit_end.strftime('%Y%m%d%H%M')}_v2.json"
    if cache.exists():
        return json.loads(cache.read_text())
    maker = WindowMaker("W_DIRECT", 432, 144)
    lo_ns = int(pd.Timestamp(C.SHARED["train_origins"][0], tz="UTC").value)
    hi_ns = int(fit_end.value)
    out = {}
    for farm in STATIC:
        for t in STATIC[farm]["turbines"]:
            sc = maker.scada(t)
            sel = (sc["ns"] >= lo_ns) & (sc["ns"] < hi_ns)
            wind = sc["wind"][sel]
            power = sc["power"][sel]
            ok = np.isfinite(wind) & np.isfinite(power) & (wind >= 0) & (power >= 0)
            wind, power = wind[ok], power[ok]
            if len(wind) < 100:
                raise RuntimeError(f"insufficient FULL SCADA pairs for {t}")
            idx = np.clip((wind / BIN_W).astype(int), 0, 60)
            med = pd.Series(power).groupby(idx).median()
            xs = med.index.to_numpy() * BIN_W + BIN_W / 2
            out[t] = {"x": xs.tolist(), "y": med.to_numpy().tolist(),
                      "n_pairs": int(len(wind))}
    cache.write_text(json.dumps(out))
    return out


def _seg_origin_grid(seg, H):
    from coldstart.manifest import WARM_POINTS, origin_bounds
    if str(seg).isdigit():
        _, lo, hi = origin_bounds(int(seg), H)
        return lo, hi, "10min"
    lo = pd.Timestamp(C.SHARED["train_origins"][0], tz="UTC") + \
        pd.Timedelta(minutes=10 * WARM_POINTS)
    hi = pd.Timestamp("2023-09-01 00:00", tz="UTC") - \
        pd.Timedelta(minutes=10 * H)
    return lo, hi, "1h"


def powerB_manifest(D, H, maker, mapping):
    """Farm-level (farm, origin) keys with the same D bounds, 24h selection
    tail, 256-window seed-42 subset and H-purge rule as the wind manifests."""
    from coldstart.manifest import N_SELECT, SEED, SELECT_HOURS
    cache = RUN_ROOT / "manifests" / f"powerB_D{D}_H{H}"
    meta_p = cache / "manifest.json"
    if meta_p.exists():
        return cache
    cache.mkdir(parents=True, exist_ok=True)
    lo, hi, freq = _seg_origin_grid(D, H)
    grid = pd.date_range(lo, hi, freq=freq)
    select_from = hi - pd.Timedelta(hours=SELECT_HOURS)
    train_hi = select_from - pd.Timedelta(minutes=10 * H)
    train_keys, select_pool, dropped = [], [], {}
    for farm in STATIC:
        for origin in grid:
            rec, reason = powerB_window(maker, mapping, farm,
                                        int(origin.value), H)
            if rec is None:
                dropped[reason] = dropped.get(reason, 0) + 1
                continue
            key = {"farm": farm, "origin": str(origin)}
            if origin >= select_from:
                select_pool.append(key)
            elif origin <= train_hi:
                train_keys.append(key)
    import random as _r
    rng = _r.Random(SEED)
    rng.shuffle(select_pool)
    select_keys = select_pool[:N_SELECT]
    meta = {"segment": str(D), "H_points": H,
            "mapping_fit": "SCADA strictly before select_from "
                           "(leakage fix v2); cache key carries fit-end",
            "origin_lo": str(lo), "origin_hi": str(hi),
            "select_from": str(select_from), "train_hi": str(train_hi),
            "purge_rule": "train label segment (origin, origin+H] ends <= select_from",
            "n_train": len(train_keys), "n_select_pool": len(select_pool),
            "n_select": len(select_keys), "seed": SEED,
            "dropped": dropped,
            "mapping": f"power_map_D{D}.json (D-fit only)"}
    (cache / "train_keys.json").write_text(json.dumps(train_keys))
    (cache / "select_keys.json").write_text(json.dumps(select_keys))
    meta_p.write_text(json.dumps(meta, indent=1))
    return cache


def _powerB_build_windows(maker, mapping, keys, H, clean_masks=None,
                          power_override=None):
    out = []
    for k in keys:
        rec, reason = powerB_window(maker, mapping, k["farm"],
                                    int(pd.Timestamp(k["origin"]).value), H,
                                    clean_masks, power_override)
        if rec is None:
            raise RuntimeError(f"manifest key failed to build: {k}: {reason}")
        out.append(rec)
    return out


def _resid_rmse(preds, windows, H):
    se, n = 0.0, 0
    for w, p in zip(windows, preds):
        m = w["label_mask"][:H] & np.isfinite(w["label"][:H])
        if m.any():
            se += float(((np.asarray(p[:H])[m] - w["label"][:H][m]) ** 2).sum())
            n += int(m.sum())
    return float(np.sqrt(se / max(n, 1)))


class _ResidGRU:
    """From-scratch farm-total residual net for october_sp powerB cells:
    GRU(1->32) over the 432-point residual history + MLP head to H points.
    Input standardized with D-train statistics only."""

    def __init__(self, H):
        import torch.nn as nn
        self.H = H
        self.gru = nn.GRU(1, 32, batch_first=True)
        self.head = nn.Sequential(nn.Linear(32, 64), nn.ReLU(),
                                  nn.Linear(64, H))

    def parameters(self):
        return list(self.gru.parameters()) + list(self.head.parameters())

    def __call__(self, x):
        o, _ = self.gru(x.unsqueeze(-1))
        return self.head(o[:, -1])


def powerB_cell(model, D, H, smoke=False, device="cuda"):
    from coldstart.arm_blocks import run_tag
    wind_arm = os.environ.get("KP_WIND_ARM") or None
    cleaning = os.environ.get("KP_CLEANING") or "original"

    import random
    import time
    import torch
    from fm_finetune import configs as C
    cell = f"D{D}_H{H}"
    suffix = "__smoke" if smoke else ""
    _was = run_tag(wind_arm, cleaning if cleaning != "original" else None)
    run_dir = RUN_ROOT / "runs" / f"powerB__{model}__{cell}{_was}{suffix}"
    out_dir = RUN_ROOT / "eval" / f"powerB__{model}__{cell}{_was}{suffix}"
    run_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    from coldstart.arm_blocks import run_tag
    from coldstart.cleaning import masks_for as _mf
    wind_arm = os.environ.get("KP_WIND_ARM") or None
    cleaning = os.environ.get("KP_CLEANING") or (
        wind_arm if wind_arm in ("causal", "clean") else "original")
    if cleaning == "clean":
        cleaning = "causal"
    maker = WindowMaker("W_DIRECT", 432, 144)
    mapping = fit_power_map_seg(D, H=H,
                                clean=(cleaning if cleaning != "original"
                                       else False))
    man = powerB_manifest(D, H, maker, mapping)
    clean_masks = None
    power_override = None
    if cleaning != "original":
        clean_masks = {}
        power_override = {} if cleaning == "teammate" else None
        for farm in STATIC:
            for t in STATIC[farm]["turbines"]:
                sc = maker.scada(t)
                clean_masks[t] = _mf(
                    cleaning, sc["ns"], sc["wind"], sc["power"],
                    sc.get("had_raw_row", np.isfinite(sc["wind"])),
                    available=sc.get("available"), turbine_id=t)
                if power_override is not None:
                    power_override[t] = clean_masks[t]["power_target"]
    train_keys = json.loads((man / "train_keys.json").read_text())
    select_keys = json.loads((man / "select_keys.json").read_text())
    if smoke:
        train_keys, select_keys = train_keys[:64], select_keys[:64]
    train_w = _powerB_build_windows(maker, mapping, train_keys, H,
                                    clean_masks, power_override)
    val_w = _powerB_build_windows(maker, mapping, select_keys, H,
                                  clean_masks, power_override)

    frozen = model.endswith("_frozen")
    summary = {"config": f"powerB__{model}__{cell}", "D": D, "H_points": H,
               "wind_arm": wind_arm or "none", "cleaning": cleaning,
               "n_train": len(train_w), "n_select": len(val_w),
               "series": "farm-total residual vs D-fit NWP base",
               "mapping": f"power_map_D{D} (D-day SCADA only)"}
    if model == "october_sp":
        torch.manual_seed(42); np.random.seed(42); random.seed(42)
        hist_all = np.stack([w["hist"] for w in train_w])
        mu, sd = float(hist_all.mean()), float(hist_all.std() + 1e-8)
        net = _ResidGRU(H)
        params = net.parameters()
        for p in params:
            p.requires_grad_(True)
        net.gru.to(device); net.head.to(device)
        opt = torch.optim.AdamW(params, lr=1e-3)
        rng = np.random.RandomState(42)
        best, stale, best_state, history = float("inf"), 0, None, []
        epochs = 2 if smoke else 60
        xtr = torch.as_tensor((hist_all - mu) / sd, dtype=torch.float32)
        ytr = torch.as_tensor(np.stack([w["label"][:H] for w in train_w]),
                              dtype=torch.float32)
        mtr = torch.as_tensor(np.stack([w["label_mask"][:H] for w in train_w]))
        xva = torch.as_tensor((np.stack([w["hist"] for w in val_w]) - mu) / sd,
                              dtype=torch.float32)
        yva = torch.as_tensor(np.stack([w["label"][:H] for w in val_w]),
                              dtype=torch.float32)
        mva = torch.as_tensor(np.stack([w["label_mask"][:H] for w in val_w]))
        for epoch in range(1, epochs + 1):
            perm = rng.permutation(len(train_w))
            for i in range(0, len(perm), 64):
                idx = perm[i:i + 64]
                x = xtr[idx].to(device); y = ytr[idx].to(device)
                m = mtr[idx].to(device)
                pred = net(x)
                loss = (((pred - y) * m) ** 2).sum() / m.sum().clamp(min=1)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step()
            with torch.no_grad():
                pred = net(xva.to(device))
                vm = mva.to(device)
                vloss = float((((pred - yva.to(device)) * vm) ** 2).sum()
                              / vm.sum().clamp(min=1))
            history.append({"epoch": epoch, "val_mse": vloss})
            if vloss < best - 1e-6:
                best, stale = vloss, 0
                best_state = {k: v.detach().cpu().clone()
                              for k, v in
                              {**{f"gru.{k}": v for k, v in net.gru.state_dict().items()},
                               **{f"head.{k}": v for k, v in net.head.state_dict().items()}}.items()}
                best_epoch = epoch
            else:
                stale += 1
            if stale >= 10:
                break
        net.gru.load_state_dict({k[4:]: v for k, v in best_state.items()
                                 if k.startswith("gru.")})
        net.head.load_state_dict({k[5:]: v for k, v in best_state.items()
                                  if k.startswith("head.")})

        def predict_fn(windows):
            x = torch.as_tensor((np.stack([w["hist"] for w in windows]) - mu)
                                / sd, dtype=torch.float32).to(device)
            with torch.no_grad():
                return net(x).cpu().numpy()
        summary.update({"budget_id": "epoch60patience10", "best_epoch": best_epoch,
                        "best_val_mse": best, "epochs": epoch,
                        "input_stats": {"mean": mu, "std": sd},
                        "history": history})
    else:
        base = model.split("_")[0]
        from fm_finetune.train import set_seed
        set_seed(C.SHARED["seed"])
        if base == "timesfm3":
            from coldstart.timesfm3_adapter import (attach_lora as tf3_attach,
                                                    load_tf3, pinball_loss,
                                                    predict_median,
                                                    update_reload_check)
            _, model_fm, _ = load_tf3(device)
            if not frozen:
                peft_model, arm_report = tf3_attach(model_fm, "attn_qkvo")
                summary["arm"] = arm_report["matched_modules"]
                summary["trainable_params"] = arm_report["trainable_params"]
            else:
                peft_model = model_fm

            def loss_of(pm, batch):
                return pinball_loss(pm, list(batch["hist"]), batch["label"],
                                    batch["label_mask"], H, device)

            def predict_resid(pm, windows_):
                return predict_median(pm, [w["hist"] for w in windows_], H,
                                      device)

            def reload_evidence(pm):
                return update_reload_check(pm, train_w, H, device)
        else:
            from fm_finetune.models import (attach_lora, batch_loss,
                                            check_update_and_reload,
                                            load_base_model, predict_windows)
            model_fm = load_base_model(base, C.MODELS[base]["snapshot"],
                                       device=device)
            if not frozen:
                peft_model, arm_report = attach_lora(model_fm, base,
                                                     "attn_qkvo",
                                                     C.SHARED["lora"])
                summary["arm"] = arm_report["matched_modules"]
                summary["trainable_params"] = arm_report["trainable_params"]
            else:
                peft_model = model_fm

            def loss_of(pm, batch):
                return batch_loss(pm, base, batch)

            def predict_resid(pm, windows_):
                return predict_windows(pm, base,
                                       list(batches(windows_, 8)), device,
                                       horizon=H).numpy()[:, :H]

            def reload_evidence(pm):
                return check_update_and_reload(
                    pm, base, "attn_qkvo", C.MODELS[base]["snapshot"],
                    C.SHARED["lora"],
                    lambda: next(batches(train_w[:8], 8)), device=device,
                    horizon=H,
                    tol=max(1e-4, 1e-4 * float(np.std(
                        np.stack([w["hist"] for w in train_w[:64]])))))
        lead_ok = np.arange(144) < H
        for w in train_w + val_w:
            w["label_mask"] = w["label_mask"] & lead_ok

        def batches(windows, bs=8):
            for i in range(0, len(windows), bs):
                chunk = windows[i:i + bs]
                yield {"hist": np.stack([w["hist"] for w in chunk]),
                       "label": np.stack([w["label"] for w in chunk]),
                       "label_mask": np.stack([w["label_mask"] for w in chunk])}

        if not frozen:
            budget = {"MAX_EPOCHS": 30, "MIN_EPOCHS": 3, "PATIENCE": 5,
                      "STEP_CAP": 30000, "id": "ep30p5min3cap30000"}
            micro, accum = 8, 4
            opt = torch.optim.AdamW(
                [p for p in peft_model.parameters() if p.requires_grad],
                lr=C.SHARED["learning_rate"])
            rng = random.Random(C.SHARED["seed"])
            best = {"metric": float("inf"), "epoch": -1, "step": -1}
            stale, step, windows_seen = 0, 0, 0
            stop_reason = "epoch_cap"
            max_epochs = 2 if smoke else budget["MAX_EPOCHS"]
            epoch = 0
            log_path = run_dir / "train_log.jsonl"

            def log(event):
                event["t"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
                with log_path.open("a") as fh:
                    fh.write(json.dumps(event) + "\n")

            for epoch in range(1, max_epochs + 1):
                peft_model.train()
                rng.shuffle(train_w)
                micro_n = 0
                for batch in batches(train_w, micro):
                    loss = loss_of(peft_model, batch) / accum
                    loss.backward()
                    micro_n += 1
                    windows_seen += len(batch["hist"])
                    if micro_n % accum == 0:
                        opt.step(); opt.zero_grad(set_to_none=True)
                        step += 1
                        if step >= budget["STEP_CAP"]:
                            break
                if micro_n % accum != 0 and step < budget["STEP_CAP"]:
                    opt.step(); opt.zero_grad(set_to_none=True)
                    step += 1
                peft_model.eval()
                metric = _resid_rmse(predict_resid(peft_model, val_w),
                                     val_w, H)
                log({"event": "eval", "epoch": epoch, "step": step,
                     "primary_metric": metric})
                if metric < best["metric"]:
                    best = {"metric": metric, "epoch": epoch, "step": step}
                    peft_model.save_pretrained(run_dir / "best_adapter")
                    stale = 0
                elif epoch >= budget["MIN_EPOCHS"]:
                    stale += 1
                if step >= budget["STEP_CAP"]:
                    stop_reason = "step_cap"; break
                if stale >= budget["PATIENCE"]:
                    stop_reason = "patience"; break
            evidence = reload_evidence(peft_model)
            summary.update({"budget_id": budget["id"], "best": best,
                            "stop_reason": stop_reason, "epochs": epoch,
                            "optimizer_steps": step,
                            "windows_seen": windows_seen,
                            "update_reload_evidence": evidence})

        peft_model.eval()

        def predict_fn(windows):
            return predict_resid(peft_model, windows)

    # ---- report-set evaluation (both trained and frozen states) ----
    from fm_finetune.data import load_common_keys
    keys = load_common_keys(FM_RUN_DIR, C.SHARED, "val")
    origins = sorted({(k[0], pd.Timestamp(k[2])) for k in keys})
    if smoke:
        by_farm = {}
        for f, o in origins:
            by_farm.setdefault(f, []).append(o)
        origins = [(f, o) for f, ol in by_farm.items() for o in ol[:32]]
    rows, coverage = [], {"total": 0, "complete": 0}
    win_cache, order = [], []
    for farm, origin in origins:
        rec, reason = powerB_window(maker, mapping, farm, int(origin.value), H)
        if rec is None:
            coverage["total"] += 1
            continue
        win_cache.append(rec); order.append((farm, origin))
    preds = predict_fn(win_cache) if win_cache else np.zeros((0, H))
    for rec, (farm, origin), p in zip(win_cache, order, preds):
        for j in range(H):
            coverage["total"] += 1
            if not rec["fut_complete"][j]:
                continue
            coverage["complete"] += 1
            rows.append({"farm": farm, "origin": origin, "lead_idx": j,
                         "pred_total": float(rec["base_fut"][j] + p[j]),
                         "base_total": float(rec["base_fut"][j]),
                         "label_total": float(rec["obs_fut"][j])})
    df = pd.DataFrame(rows)
    df.to_parquet(out_dir / "points_power.parquet", index=False)
    sc_out = score_farm(df, f"powerB__{model}__{cell}", D, H)
    sc_out["coverage"] = coverage
    base_df = df[["farm", "origin", "lead_idx", "label_total"]].copy()
    base_df["pred_total"] = df["base_total"]
    sc_out["base_reference"] = score_farm(base_df, f"powerB_base__{cell}", D, H)["farms"]
    sc_out["base_definition"] = ("sum over turbines of D-fit binned-median "
                                 "mapping on same-origin available NWP wind "
                                 "(+7h rule); mapping fitted on D only")
    sc_out["n_failures"] = coverage["total"] - coverage["complete"]
    (out_dir / "score_val.json").write_text(json.dumps(sc_out, indent=1, default=str))
    summary["wall_seconds"] = time.time() - t0
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=1, default=str))
    return sc_out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("route", choices=["A", "B"])
    ap.add_argument("--model", required=True)
    ap.add_argument("--D", required=True)
    ap.add_argument("--H", type=int, required=True)
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    if args.route == "A":
        out = route_A(args.model, args.D, args.H)
    else:
        out = powerB_cell(args.model, args.D, args.H, smoke=args.smoke,
                          device=args.device)
    print(json.dumps({"config": out["config"],
                      "kelmarsh": out["farms"].get("Kelmarsh"),
                      "penmanshiel": out["farms"].get("Penmanshiel")}, indent=1))

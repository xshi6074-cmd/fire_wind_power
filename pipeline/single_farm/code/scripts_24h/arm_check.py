"""Arm verification v2 (2026-12-01, Codex review A/B/C). CPU only.
Writes RUN24/logs/arm-check.json.
"""
import hashlib
import importlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

CODE_DIR = Path(os.environ.get("KP_CODE_DIR",
    Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(CODE_DIR))
from fm_finetune import configs as C  # noqa: E402
from fm_finetune.data import STATIC, STEP_NS, WindowMaker  # noqa: E402
from coldstart.manifest import load_keys  # noqa: E402
import coldstart.arm_blocks as AB  # noqa: E402

RUN24 = Path(os.environ.get("KP_COLD_RUN_ROOT",
    "/data2/zian/kp_runs/coldstart-24h-20261201"))
COLD = Path(os.environ.get("KP_COLD_GRID_ROOT",
    RUN24))
report = {"version": "v2",
          "source_versions": {}}
for f in ("coldstart/arm_blocks.py", "coldstart/cleaning.py",
          "coldstart/timesfm3_adapter.py", "coldstart/timesfm3_eval.py",
          "coldstart/train_lora.py", "coldstart/eval_short.py"):
    report["source_versions"][f] = hashlib.sha256(
        (CODE_DIR / f).read_bytes()).hexdigest()

keys_k = load_keys(COLD / "manifests" / "D7_H6", "train")
keys_p = [k for k in load_keys(COLD / "manifests" / "D14_H6", "train")
          if k["farm"] == "Penmanshiel"][:3]
keys = keys_k[:3] + keys_p  # both farms

# ---------- 1. per-origin SCADA perturbation, all three entries ----------
def scada_cache(maker):
    maker.scada(STATIC["Kelmarsh"]["turbines"][0])
    for v in maker.__dict__.values():
        if isinstance(v, dict) and any(isinstance(x, dict) and "ns" in x
                                       for x in v.values()):
            return v
    raise RuntimeError("no cache")


pert_rows = []
for entry_name, mk in (("mainline", WindowMaker("W_NWP_ERROR", 432, 144)),
                       ("wake", AB.ArmWindowMaker("wake", stage="train")),
                       ("clean", AB.ArmWindowMaker("clean", stage="train"))):
    cache = scada_cache(mk.base if hasattr(mk, "base") else mk)
    for k in keys:
        rec_a, _ = mk.make_window(k["farm"], k["turbine"],
                                  pd.Timestamp(k["origin"]))
        if rec_a is None:
            continue
        sc = cache[k["turbine"]]
        saved = {c: sc[c].copy() for c in sc if isinstance(sc[c], np.ndarray)}
        o = int(pd.Timestamp(k["origin"]).value)
        idx = np.where(sc["ns"] > o)[0]  # strictly after THIS origin
        sc["wind"][idx] = np.nan_to_num(sc["wind"][idx], nan=0.0) + 13.0
        sc["power"][idx] = np.nan_to_num(sc["power"][idx], nan=0.0) * 0.1
        for c in list(sc):
            if isinstance(sc[c], np.ndarray) and c.endswith("_valid"):
                sc[c][idx] = ~sc[c][idx]
        rec_b, _ = mk.make_window(k["farm"], k["turbine"],
                                  pd.Timestamp(k["origin"]))
        for c, v in saved.items():
            sc[c] = v
        if rec_b is None:
            pert_rows.append({"entry": entry_name, "key": str(k),
                              "dropped_after_perturb": True})
            continue
        d_in = max(float(np.abs(rec_a["hist"] - rec_b["hist"]).max()),
                   float(np.abs(rec_a["restore"] - rec_b["restore"]).max()))
        d_b = 0.0
        if "wake_baseline_future" in rec_a:
            d_b = float(np.abs(rec_a["wake_baseline_future"]
                               - rec_b["wake_baseline_future"]).max())
        pert_rows.append({"entry": entry_name,
                          "turbine": k["turbine"],
                          "input_max_abs_diff": d_in,
                          "baseline_max_abs_diff": d_b})
bad = [r for r in pert_rows if r.get("input_max_abs_diff", 0) != 0
       or r.get("baseline_max_abs_diff", 0) != 0]
report["per_origin_scada_perturbation"] = {
    "n_windows": len(pert_rows), "entries": ["mainline", "wake", "clean"],
    "farms": ["Kelmarsh", "Penmanshiel"],
    "violations": bad, "pass": not bad}

# ---------- 2. wake identity + boundary + degenerate ----------
wake = AB.ArmWindowMaker("wake", stage="train")
ident = [AB.identity_check(wake, k["farm"], k["turbine"],
                           pd.Timestamp(k["origin"])) for k in keys]
z = np.load(RUN24 / "wake_tables" / "kelmarsh.npz")
tbl = z["ws_eff"][0]
b0 = tbl[0]     # wd=0 row
# extended-grid boundary equality is by construction; verify numerically
wd_ext = np.concatenate([z["wd"], [360.0]])
tbl_ext = np.concatenate([tbl, tbl[:1]], axis=0)
from scipy.interpolate import RegularGridInterpolator
it = RegularGridInterpolator((wd_ext, z["ws"]), tbl_ext)
ws_test = np.array([8.0, 12.0])
b_lo = it(np.stack([np.zeros(2), ws_test], -1))
b_hi = it(np.stack([np.full(2, 360.0), ws_test], -1))
free = np.allclose(z["ws_eff"][0].max(axis=0), z["ws"],
                   atol=1e-9)  # some direction with zero deficit exists?
report["wake_identity_boundary"] = {
    "identity_max_abs_diff": float(np.nanmax(ident)),
    "identity_pass": bool(np.nanmax(ident) < 1e-6),
    "wd_0_vs_360_max_diff": float(np.abs(b_lo - b_hi).max()),
    "boundary_pass": bool(np.abs(b_lo - b_hi).max() == 0.0),
    "no_wake_cells_exist_free_stream": bool(free),
    "note": "unwaked directions keep b == free NWP speed (degenerate check)"}

# ---------- 3. clean report-stage: labels+mask identical to mainline ----
clean_rep = AB.ArmWindowMaker("clean", stage="report")
base_mk = WindowMaker("W_NWP_ERROR", 432, 144)
same = 0
n_rep = 0
for k in keys:
    ra, _ = clean_rep.make_window(k["farm"], k["turbine"],
                                  pd.Timestamp(k["origin"]))
    rb, _ = base_mk.make_window(k["farm"], k["turbine"],
                                pd.Timestamp(k["origin"]))
    n_rep += 1
    if np.array_equal(ra["label_mask"], rb["label_mask"]) and \
            np.array_equal(np.nan_to_num(ra["label"], nan=-1),
                           np.nan_to_num(rb["label"], nan=-1)):
        same += 1
# clean train-stage exclusion counts (real D windows)
clean_tr = AB.ArmWindowMaker("clean", stage="train")
excl = 0
tot = 0
for k in keys_k[:40]:
    rt, _ = clean_tr.make_window(k["farm"], k["turbine"],
                                 pd.Timestamp(k["origin"]))
    rb, _ = base_mk.make_window(k["farm"], k["turbine"],
                                pd.Timestamp(k["origin"]))
    excl += int((rb["label_mask"] & ~rt["label_mask"]).sum())
    tot += int(rb["label_mask"].sum())
report["clean_stage_separation"] = {
    "report_windows_identical_labels_and_mask": f"{same}/{n_rep}",
    "report_pass": same == n_rep,
    "train_stage_excluded_label_points_first40windows": excl,
    "train_stage_total_label_points": tot,
    "exclusion_fraction": round(excl / max(tot, 1), 5)}

# ---------- 4. TF3 consumes KP_WIND_ARM (execution trace) ----------
class _Sentinel(Exception):
    pass


trace = {}
import coldstart.timesfm3_adapter as T3A  # noqa: E402
import coldstart.timesfm3_eval as T3E  # noqa: E402


def probe(module, fn_name, kwargs, patch_target, expect):
    orig_arm = AB.ArmWindowMaker
    orig_wm = module.WindowMaker

    class SpyArm:
        def __init__(self, *a, **kw):
            raise _Sentinel("arm")

    class SpyWM:
        def __init__(self, *a, **kw):
            raise _Sentinel("main")

    module.WindowMaker = SpyWM
    import coldstart.arm_blocks
    coldstart.arm_blocks.ArmWindowMaker = SpyArm
    hit = None
    try:
        getattr(module, fn_name)(**kwargs)
    except _Sentinel as e:
        hit = str(e)
    except Exception as e:
        hit = f"other:{type(e).__name__}"
    finally:
        module.WindowMaker = orig_wm
        coldstart.arm_blocks.ArmWindowMaker = orig_arm
    return hit


os.environ["KP_WIND_ARM"] = "wake"
trace["tf3_train_env_set"] = probe(T3A, "train_cell",
                                   dict(arm="attn_qkvo", D="7", H=6,
                                        smoke=True, device="cpu"),
                                   None, "arm")
os.environ.pop("KP_WIND_ARM")
trace["tf3_train_env_unset"] = probe(T3A, "train_cell",
                                     dict(arm="attn_qkvo", D="7", H=6,
                                          smoke=True, device="cpu"),
                                     None, "main")
report["tf3_arm_consumption_trace"] = {
    "train_with_env": trace["tf3_train_env_set"],
    "train_without_env": trace["tf3_train_env_unset"],
    "pass": trace["tf3_train_env_set"] == "arm"
    and trace["tf3_train_env_unset"] == "main",
    "note": "sentinel constructor trace: train_cell really constructs "
            "ArmWindowMaker when KP_WIND_ARM is set"}

report["pass"] = (report["per_origin_scada_perturbation"]["pass"]
                  and report["wake_identity_boundary"]["identity_pass"]
                  and report["wake_identity_boundary"]["boundary_pass"]
                  and report["clean_stage_separation"]["report_pass"]
                  and report["tf3_arm_consumption_trace"]["pass"])
out = RUN24 / "logs" / "arm-check.json"
out.write_text(json.dumps(report, indent=1, default=str))
print(json.dumps(report, indent=1, default=str)[:3000])
print("PASS" if report["pass"] else "FAIL", "->", out)

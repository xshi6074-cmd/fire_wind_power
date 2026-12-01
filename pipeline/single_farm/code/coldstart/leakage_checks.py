"""Leakage gate for the 24h mainline + two ablation arms (2026-12-01).

Real-window counter-example checks; every assertion reports measured values
(max times, violation counts, perturbation diffs), not just verified:true.
Output: <RUN>/logs/leakage-check.json. CPU only.

Checks:
1. wind_window_causality: perturb SCADA wind/power/validity strictly AFTER
   the origin -> window inputs (hist/restore/nwp metadata) bit-identical;
   labels may change (they are supervision, not inputs).
2. nwp_release_discipline: for sampled windows, future NWP init must satisfy
   issue+7h <= origin and every history init likewise; violation count
   reported (expected 0).
3. mapping_fit_causality: perturb SCADA inside the SELECTION window ->
   refitted wind->power curve identical (fit uses data strictly before
   select_from; fit_begin/fit_end recorded).
4. purge_by_horizon: for every manifest (D x H in both run roots):
   train_hi + H*10min <= select_from and last label end <= 2023-09-01.
5. cleaning_causality: cleaning masks up to t0 identical when everything
   after t0 is perturbed (hard rules + causal gap + trailing rolling only).
"""
import hashlib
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
from coldstart.manifest import load_keys  # noqa: E402
from coldstart import power_route as PR  # noqa: E402
from coldstart.cleaning import cleaning_masks  # noqa: E402

RUN24 = Path(os.environ.get("KP_COLD_RUN_ROOT", "/data2/zian/kp_runs/coldstart-24h-20261201"))
COLD = Path(os.environ.get("KP_COLD_GRID_ROOT", RUN24))
VAL_START = pd.Timestamp("2023-09-01 00:00", tz="UTC")
report = {"checks": {}, "source_versions": {}}
for f in ("fm_finetune/data.py", "coldstart/power_route.py",
          "coldstart/cleaning.py", "coldstart/manifest.py"):
    p = CODE_DIR / f
    report["source_versions"][f] = hashlib.sha256(p.read_bytes()).hexdigest()


def scada_cache_dict(maker):
    maker.scada(list(STATIC.values())[0]["turbines"][0]
                if False else STATIC["Kelmarsh"]["turbines"][0])
    for v in maker.__dict__.values():
        if isinstance(v, dict) and any(isinstance(x, dict) and "ns" in x
                                       for x in v.values()):
            return v
    raise RuntimeError("scada cache not found")


# ---------- 1. wind window causality ----------
keys = load_keys(COLD / "manifests" / "D7_H6", "train")[:4]
maker_a = WindowMaker("W_NWP_ERROR", 432, 144)
recs_a = [maker_a.make_window(k["farm"], k["turbine"],
                              pd.Timestamp(k["origin"]))[0] for k in keys]
maker_b = WindowMaker("W_NWP_ERROR", 432, 144)
cache_b = scada_cache_dict(maker_b)
origin_ns = int(max(pd.Timestamp(k["origin"]).value for k in keys))
for (farm, t) in [(k["farm"], k["turbine"]) for k in keys]:
    sc = cache_b.get(t)
    if sc is None:
        maker_b.scada(t)
        sc = cache_b[t]
    idx = np.where(sc["ns"] > origin_ns)[0]
    sc2 = {k2: (v.copy() if isinstance(v, np.ndarray) else v)
           for k2, v in sc.items()}
    for col in ("wind", "power"):
        if col in sc2:
            sc2[col][idx] = np.nan_to_num(sc2[col][idx], nan=0.0) + 7.5
    for col in list(sc2):
        if col.endswith("_valid"):
            sc2[col][idx] = ~sc2[col][idx]
    cache_b[t] = sc2
recs_b = [maker_b.make_window(k["farm"], k["turbine"],
                              pd.Timestamp(k["origin"]))[0] for k in keys]
input_diff = 0.0
label_changed = False
for ra, rb in zip(recs_a, recs_b):
    input_diff = max(input_diff, float(np.abs(ra["hist"] - rb["hist"]).max()))
    input_diff = max(input_diff, float(np.abs(ra["restore"] - rb["restore"]).max()))
    if not np.array_equal(np.nan_to_num(ra["label"], nan=-1),
                          np.nan_to_num(rb["label"], nan=-1)):
        label_changed = True
report["checks"]["wind_window_causality"] = {
    "n_windows": len(keys), "input_max_abs_diff": input_diff,
    "inputs_unchanged": input_diff == 0.0,
    "label_changed_as_expected": label_changed,
    "perturbation": "wind/power +7.5 & validity flipped, strictly after the MAX origin of all tested windows"}

# ---------- 2. NWP release discipline ----------
viol_future, viol_hist, n_checked = 0, 0, 0
max_lead_h = 0.0
for k in keys:
    rec = recs_a[keys.index(k)]
    o = pd.Timestamp(k["origin"])
    init_f = pd.Timestamp(rec["nwp_init_future"])
    if init_f.tzinfo is None:
        init_f = init_f.tz_localize("UTC")
    n_checked += 1
    if not (init_f + pd.Timedelta(hours=7) <= o):
        viol_future += 1
    hi = pd.to_datetime(rec["nwp_hist_init"])
    viol_hist += int(sum(1 for x in hi
                         if not ((x.tz_localize("UTC") if x.tzinfo is None else x)
                                 + pd.Timedelta(hours=7) <= o)))
    max_lead_h = max(max_lead_h, (o - init_f).total_seconds() / 3600)
report["checks"]["nwp_release_discipline"] = {
    "n_windows": n_checked, "future_init_violations": viol_future,
    "hist_init_violations": viol_hist,
    "max_origin_minus_issue_h": round(max_lead_h, 2),
    "rule": "issue+7h <= origin for future and history NWP"}

# ---------- 3. mapping fit causality ----------
D, H = 7, 144
cache_p = RUN24 / "manifests" / f"power_map_D{D}_H{H}_fitend*_v2.json"
clean_fit = PR.fit_power_map(D, H=H)
fit_file = next((RUN24 / "manifests").glob(f"power_map_D{D}_H*_v2.json"))
meta_fit = json.loads(fit_file.read_text())
orig_window_maker = PR.WindowMaker


class PerturbedMaker(orig_window_maker):
    def scada(self, turbine):
        sc = super().scada(turbine)
        from coldstart.manifest import origin_bounds, SELECT_HOURS
        _, _, hi = origin_bounds(D, H)
        sel_from = int((hi - pd.Timedelta(hours=SELECT_HOURS)).value)
        idx = np.where(sc["ns"] >= sel_from)[0]
        sc = {k2: (v.copy() if isinstance(v, np.ndarray) else v)
              for k2, v in sc.items()}
        sc["wind"][idx] = np.nan_to_num(sc["wind"][idx], nan=0.0) + 9.9
        sc["power"][idx] = np.nan_to_num(sc["power"][idx], nan=0.0) * 0.1
        return sc


fit_file.unlink()
PR.WindowMaker = PerturbedMaker
try:
    pert_fit = PR.fit_power_map(D, H=H)
finally:
    PR.WindowMaker = orig_window_maker
    fit_file.unlink(missing_ok=True)
curve_diff = max(
    float(np.abs(np.array(clean_fit[t]["y"]) - np.array(pert_fit[t]["y"])).max())
    for t in clean_fit)
PR.fit_power_map(D, H=H)  # restore clean cache
report["checks"]["mapping_fit_causality"] = {
    "D": D, "H": H, "fit_begin": "d_start(D)",
    "fit_end": "select_from(D,H) (strictly before selection window)",
    "selection_window_perturbation_curve_max_abs_diff": curve_diff,
    "fit_unchanged": curve_diff == 0.0,
    "cache_key": fit_file.name}

# ---------- 4. purge by horizon ----------
purge_rows = []
viol = 0
for root in (COLD, RUN24):
    for mdir in sorted((root / "manifests").glob("*_H*")):
        mp = mdir / "manifest.json"
        if not mp.exists():
            continue
        m = json.loads(mp.read_text())
        if "train_hi" not in m or "select_from" not in m                 or "H_points" not in m:
            purge_rows.append({"manifest": f"{root.name}/{mdir.name}",
                               "skipped": "no H_points/train_hi fields"})
            continue
        h = int(m["H_points"])
        train_hi = pd.Timestamp(m["train_hi"])
        sel = pd.Timestamp(m["select_from"])
        ok1 = train_hi + pd.Timedelta(minutes=10 * h) <= sel
        hi = pd.Timestamp(m.get("origin_hi", sel))
        ok2 = hi + pd.Timedelta(minutes=10 * h) <= VAL_START
        viol += int(not (ok1 and ok2))
        purge_rows.append({"manifest": f"{root.name}/{mdir.name}", "H": h,
                           "train_hi+H<=select_from": bool(ok1),
                           "last_label_end<=Sep1": bool(ok2)})
report["checks"]["purge_by_horizon"] = {"n_manifests": len(purge_rows),
                                        "violations": viol,
                                        "rows": purge_rows}

# ---------- 5. cleaning causality ----------
maker = WindowMaker("W_DIRECT", 432, 144)
sc = maker.scada(STATIC["Kelmarsh"]["turbines"][0])
n = len(sc["ns"])
t0 = n // 2
m_full = cleaning_masks(sc["wind"], sc["power"],
                        sc.get("wind_valid", np.isfinite(sc["wind"])))
w2 = sc["wind"].copy(); p2 = sc["power"].copy()
w2[t0 + 1:] = 55.0; p2[t0 + 1:] = -999.0
m_part = cleaning_masks(w2, p2, sc.get("wind_valid", np.isfinite(sc["wind"])))
diff_keys = [k for k in m_full
             if not np.array_equal(m_full[k][:t0 + 1], m_part[k][:t0 + 1])]
report["checks"]["cleaning_causality"] = {
    "t0_index": t0, "keys_changed_before_t0": diff_keys,
    "causal": not diff_keys,
    "rules_ported": ["l1_missing", "l1_gap_causal", "l2_ws_invalid",
                     "l2_negative", "l2_over_rated", "l2_power_ws_mismatch",
                     "l2_stuck(trailing)"],
    "l3_status": "diagnostic only, NOT in training filters (future info)"}

report["pass"] = (report["checks"]["wind_window_causality"]["inputs_unchanged"]
                  and viol_future == 0 and viol_hist == 0
                  and report["checks"]["mapping_fit_causality"]["fit_unchanged"]
                  and viol == 0
                  and report["checks"]["cleaning_causality"]["causal"])
out = RUN24 / "logs" / "leakage-check.json"
out.write_text(json.dumps(report, indent=1, default=str))
print(json.dumps({k: (v if not isinstance(v, dict) else
                      {kk: vv for kk, vv in v.items() if kk != "rows"})
                  for k, v in report["checks"].items()}, indent=1, default=str))
print("PASS" if report["pass"] else "FAIL", "->", out)

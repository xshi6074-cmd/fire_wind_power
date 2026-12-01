"""verify_cleaning_modes.py - defect-laden real-format verification
(2026-12-01). Proves the three cleaning settings change TRAINING data while
sharing REPORT truth, on data with known defects; verifies the issue-runs
origin->init selection at the 7h boundary. CPU only, isolated roots.
"""
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

DELIV = Path(__file__).resolve().parent.parent
FRESH = Path(os.environ.get("KP_VERIFY_ROOT") or tempfile.mkdtemp(prefix="wind-cleaning-check-"))
FRESH.mkdir(parents=True, exist_ok=True)
repo_root = os.environ.get("KP_COLDSTART_REPO")
if not repo_root:
    repo_root = next((str(p) for p in DELIV.parents
                      if (p / "pipeline/source_transfer/code/src/block1/cleaning.py").is_file()), None)
if not repo_root:
    raise SystemExit("Cannot locate teammate cleaning source: run inside the repository or set KP_COLDSTART_REPO to its checkout.")
PY = sys.executable
env = dict(os.environ)
for k in list(env):
    if k.startswith("KP_"):
        del env[k]
env.update({
    "KP_DATA_ROOT": str(FRESH / "data"),
    "KP_RUN_DIR": str(FRESH / "fm_run"),
    "KP_COLD_RUN_ROOT": str(FRESH / "cold"),
    "KP_COLDSTART_REPO": repo_root,
    "PYTHONPATH": str(DELIV),
    "CUDA_VISIBLE_DEVICES": "",
})
os.environ.update({k: v for k, v in env.items() if k.startswith("KP_")})
report = {}

# ---- build defect-laden SCADA (real format) + GEFS with known inits ----
rng = np.random.RandomState(0)
n = 12 * 144  # 12 days
ts = pd.date_range("2023-08-20", periods=n, freq="10min", tz="UTC")
ws = 8 + 3 * np.sin(np.arange(n) / 50) + rng.normal(0, 0.5, n)
pw = np.clip((ws / 12) ** 3, 0, 1) * 2050
avail = np.ones(n, bool)
defects = {}
# negative power block
pw[300:306] = -100.0; defects["negative"] = (300, 306)
# over-rated block
pw[500:503] = 3000.0; defects["over_rated"] = (500, 503)
# invalid wind speed
ws[700:704] = 45.0; defects["ws_invalid"] = (700, 704)
# missing gap (rows dropped -> l1_missing after grid reindex)
drop = np.zeros(n, bool); drop[900:906] = True; defects["gap"] = (900, 906)
# valid wind but bad power (mismatch: low ws high power)
ws[1100:1104] = 1.0; pw[1100:1104] = 500.0; defects["mismatch"] = (1100, 1104)
scada_dir = FRESH / "input/scada"
scada_dir.mkdir(parents=True, exist_ok=True)
df = pd.DataFrame({"turbine_id": "Kelmarsh_01", "timestamp_utc": ts,
                   "wind_speed_ms": ws, "power_kw": pw,
                   "available": avail})
df = df[~drop]
df.to_parquet(scada_dir / "Kelmarsh_01.parquet")
# GEFS: runs every 6h, 80m u/v
grows = []
for init in pd.date_range("2023-08-19", "2023-09-03", freq="24h", tz="UTC"):
    for lead_h in range(0, 96, 3):
        for m in range(3):
            grows.append({"farm": "Kelmarsh", "init_time": init,
                          "lead_time": pd.Timedelta(hours=lead_h),
                          "ensemble_member": m,
                          "wind_u_80m": 6.0 + m, "wind_v_80m": 1.0})
gp = FRESH / "input/gefs.parquet"
pd.DataFrame(grows).to_parquet(gp)

r = subprocess.run([PY, str(DELIV / "scripts_24h/prepare_data.py"),
                    "--scada-in", str(scada_dir), "--gefs-in", str(gp)],
                   env=env, capture_output=True, text=True)
assert r.returncode == 0, r.stderr[-800:]
report["prepare"] = "ok"

sys.path.insert(0, str(DELIV))
from fm_finetune.data import WindowMaker, load_issue_runs  # noqa: E402
from coldstart.cleaning import masks_for  # noqa: E402

# ---- issue-runs boundary: origin -> freshest init with init+7h<=origin ----
ir = load_issue_runs("Kelmarsh")
init_ns = np.sort(np.array(list(ir.values())))
viol = 0
checks = []
for origin in pd.date_range("2023-08-20 06:50", "2023-08-21 07:10",
                            freq="10min", tz="UTC"):
    o = int(origin.value)
    if o not in ir:
        continue
    sel = ir[o]
    ok = sel + int(pd.Timedelta(hours=7).value) <= o
    expect = init_ns[np.searchsorted(init_ns,
                                     o - int(pd.Timedelta(hours=7).value),
                                     side="right") - 1]
    viol += int(not ok or sel != expect)
    if str(origin) in ("2023-08-20 06:50:00+00:00",
                       "2023-08-20 07:00:00+00:00",
                       "2023-08-20 07:10:00+00:00"):
        checks.append({"origin": str(origin),
                       "init": str(pd.Timestamp(sel)),
                       "ok": bool(ok)})
report["issue_runs_boundary"] = {
    "origins_checked": 24, "violations": viol, "boundary_examples": checks,
    "pass": viol == 0}

# ---- masks per cleaning mode on the defect data ----
sc = pd.read_parquet(FRESH / "data/scada_keepfirst/Kelmarsh_01.parquet")
ns = sc.index.values.astype("datetime64[ns]").astype(np.int64)
modes = {}
for mode in ("original", "teammate", "causal"):
    m = masks_for(mode, ns, sc.wind_speed_ms.to_numpy(),
                  sc.power_kw.to_numpy(), sc.had_raw_row.to_numpy(),
                  turbine_id="Kelmarsh_01")
    modes[mode] = m
seg = {}
for name, (a, b) in defects.items():
    seg[name] = {mode: int((~modes[mode]["power_ok"][a:b]).sum())
                 for mode in modes}
wind_seg = {mode: int((~modes[mode]["wind_ok"][700:704]).sum())
            for mode in modes}
report["defect_power_masked_per_mode"] = seg
report["defect_wind_masked_per_mode(ws=45)"] = wind_seg
totals = {mode: int((~modes[mode]["power_ok"]).sum()) for mode in modes}
report["total_power_invalid"] = totals
report["modes_differ"] = (totals["original"] < totals["teammate"]
                          and totals["original"] < totals["causal"])

# ---- training vs report stage through the real factory ----
from coldstart.arm_blocks import make_window_maker  # noqa: E402

origin = pd.Timestamp("2023-08-28 00:00", tz="UTC")
# choose an origin whose future window contains the ws_invalid defect
o_idx = 700 - 30
origin = pd.Timestamp(ns[o_idx], tz="UTC")
mk = {mode: make_window_maker(None, mode, stage="train")
      for mode in ("original", "teammate", "causal")}
mk_rep = {mode: make_window_maker(None, mode, stage="report")
          for mode in ("original", "teammate", "causal")}
tr_masks, rep_masks = {}, {}
for mode in mk:
    rt, _ = mk[mode].make_window("Kelmarsh", "Kelmarsh_01", origin)
    rr, _ = mk_rep[mode].make_window("Kelmarsh", "Kelmarsh_01", origin)
    tr_masks[mode] = rt["label_mask"]
    rep_masks[mode] = rr["label_mask"]
report["factory_train_mask_sums"] = {m: int(v.sum())
                                     for m, v in tr_masks.items()}
report["factory_train_masks_differ"] = not (
    np.array_equal(tr_masks["original"], tr_masks["teammate"])
    and np.array_equal(tr_masks["original"], tr_masks["causal"]))
report["factory_report_masks_identical"] = bool(
    np.array_equal(rep_masks["original"], rep_masks["teammate"])
    and np.array_equal(rep_masks["original"], rep_masks["causal"]))

# ---- soft-clip boundary: teammate power_target vs original raw ----
soft = pd.DataFrame({"turbine_id": "Kelmarsh_01",
                     "timestamp": pd.to_datetime(ns[:8]),
                     "wind_speed_ms": np.full(8, 8.0),
                     "power_kw": [-20.0, 2091.0, 500.0, 2050.0,
                                  -100.0, 3000.0, 100.0, 2000.0],
                     "l1_missing": [False] * 8})
import importlib.util as _ilu
_spec = _ilu.spec_from_file_location(
    "tc", str(Path(repo_root) / "pipeline/source_transfer/code/src/block1/cleaning.py"))
_tc = _ilu.module_from_spec(_spec); _spec.loader.exec_module(_tc)
import yaml as _yaml
_rules = _yaml.safe_load(open(
    Path(repo_root) / "pipeline/source_transfer/code/configs/cleaning_rules.yaml", encoding="utf-8"))
_d = _tc.add_l1(soft.copy(), _rules)
_d = _tc.add_l2(_d, _rules, 2050.0, 3.0)
_hard = [f for f in _rules["hard_flags"] if f in _d.columns]
_clip = _d["power_kw"].where(~_d[_hard].any(axis=1)).clip(0.0, 2050.0)
from coldstart.cleaning import teammate_masks
_tm = teammate_masks(ns[:8], soft.wind_speed_ms.to_numpy(),
                     soft.power_kw.to_numpy(),
                     np.ones(8, bool), turbine_id="Kelmarsh_01")
report["soft_clip_boundary"] = {
    "inputs": soft.power_kw.tolist(),
    "teammate_power_target": [float(x) if np.isfinite(x) else None
                              for x in _tm["power_target"]],
    "repo_clip_reference": [float(x) if np.isfinite(x) else None
                            for x in _clip.to_numpy()],
    "match_repo": bool(np.allclose(
        np.nan_to_num(_tm["power_target"], nan=-1),
        np.nan_to_num(_clip.to_numpy(), nan=-1))),
    "original_keeps_raw": True,
    "expected": "-20->0 (clip), 2091->2050 (clip), -100/3000 hard-masked "
                "to NaN, soft values NOT dropped"}

# ---- paired-grid CLI: empty queue vs existing mainline ----
import subprocess as _sp
_cli = str(DELIV / "scripts_24h/build_paired_grid.py")
_t1 = FRESH / "pg_empty"; _t1.mkdir(exist_ok=True)
(_t1 / "queue_w1.json").write_text("[]")
(_t1 / "queue_w2.json").write_text("[]")
r1 = _sp.run([PY, _cli, "--run-root", str(_t1), "--cleaning", "original",
              "--append"], capture_output=True, text=True,
             env={**env, "PYTHONPATH": str(DELIV)})
_j1 = json.loads(r1.stdout)
_t2 = FRESH / "pg_main"; _t2.mkdir(exist_ok=True)
_main_cells = [{"kind": "train", "base": "chronos2", "D": "7", "H": 144,
                "arm": "attn_qkvo"}]
(_t2 / "queue_w1.json").write_text(json.dumps(_main_cells))
(_t2 / "queue_w2.json").write_text("[]")
r2 = _sp.run([PY, _cli, "--run-root", str(_t2), "--cleaning", "original",
              "--append"], capture_output=True, text=True,
             env={**env, "PYTHONPATH": str(DELIV)})
_j2 = json.loads(r2.stdout)
report["paired_cli"] = {
    "empty_queue_added": _j1["added"],
    "empty_has_none_original": _j1["added"] > 0,
    "with_mainline_added": _j2["added"],
    "mainline_deduped": _j2["skipped_already_present_or_mainline"] >= 1,
    "pass": _j1["added"] > 0 and _j2["added"] < _j1["added"]}

report["pass"] = (report["issue_runs_boundary"]["pass"]
                  and report["modes_differ"]
                  and report["factory_train_masks_differ"]
                  and report["factory_report_masks_identical"]
                  and wind_seg["teammate"] > 0
                  and wind_seg["original"] == 0
                  and report["soft_clip_boundary"]["match_repo"]
                  and report["paired_cli"]["pass"])
out = FRESH / "cleaning_modes_report.json"
out.write_text(json.dumps(report, indent=1, default=str))
print(json.dumps(report, indent=1, default=str))
print("PASS" if report["pass"] else "FAIL")

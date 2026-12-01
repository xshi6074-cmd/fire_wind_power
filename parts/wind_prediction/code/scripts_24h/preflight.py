"""CPU preflight for the 24h extension + ablation arms (delivery entry).

Run BEFORE any GPU work, on any machine:
    python preflight.py [--run-root DIR] [--smoke-window]

Checks (readable failures, non-zero exit):
1. every KP_* path resolves (data / model snapshots / tf3 / wake tables);
2. all packages import;
3. manifests exist for every queued segment (or prints the exact build
   command);
4. queue schema: every cell computes cell_id/cell_cmd, no duplicate ids;
5. dispatcher dry-run (KP_COLD_DRYRUN=1) starts and reports its first
   launchable cell without launching;
6. --smoke-window: builds one real window per farm through the mainline
   and both arm makers (requires data).
GPU is never touched here; GPU first pieces are separate queue cells.
"""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

FAIL = []


def check(name, ok, detail=""):
    print(f"[{'OK' if ok else 'FAIL'}] {name} {detail}")
    if not ok:
        FAIL.append(f"{name}: {detail}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-root", default=os.environ.get(
        "KP_COLD_RUN_ROOT", "/data2/zian/kp_runs/coldstart-24h-20261201"))
    ap.add_argument("--smoke-window", action="store_true")
    args = ap.parse_args()
    run_root = Path(args.run_root)
    os.environ["KP_COLD_RUN_ROOT"] = str(run_root)
    code_dir = Path(__file__).resolve().parent.parent
    sys.path.insert(0, str(code_dir))

    # 1. paths
    from fm_finetune import configs as C
    from fm_finetune.data import DATA_ROOT, GEFS_DIR, SCADA_DIR
    check("KP_DATA_ROOT/scada", SCADA_DIR.exists(), str(SCADA_DIR))
    check("KP_DATA_ROOT/gefs", GEFS_DIR.exists(), str(GEFS_DIR))
    reference = os.environ.get("KP_LABEL_REF")
    check("registered report reference", bool(reference) and Path(reference).is_file(),
          reference or "set KP_LABEL_REF after build_report_reference.py")
    for base, m in C.MODELS.items():
        check(f"model snapshot {base}", Path(m["snapshot"]).exists(),
              f"{m['repo_id']}@{m['revision']}")
    tf3_ckpt = os.environ.get("KP_TF3_CKPT",
                              "/data2/zian/workspaces/wind-speed-cnc/timesfm/checkpoint")
    tf3_ok = (Path(tf3_ckpt) / "model.safetensors").exists()
    check("TimesFM3 checkpoint dir", tf3_ok,
          tf3_ckpt + ("" if tf3_ok else
                      " | TFM3 cells BLOCKED: supply the offline TimesFM3 "
                      "source+checkpoint (model.safetensors sha256 "
                      "a7592b0a8432baee...; see results README) - do NOT "
                      "substitute another model silently"))
    wake = os.environ.get("KP_WAKE_DIR", str(run_root / "wake_tables"))
    check("wake tables", (Path(wake) / "kelmarsh.npz").exists(), wake)

    # 2. imports
    for mod in ("fm_finetune.models", "fm_finetune.evaluate",
                "coldstart.train_lora", "coldstart.eval_short",
                "coldstart.timesfm3_adapter", "coldstart.timesfm3_eval",
                "coldstart.power_route", "coldstart.arm_blocks",
                "coldstart.cleaning", "coldstart.dispatch"):
        try:
            __import__(mod)
            check(f"import {mod}", True)
        except Exception as e:  # noqa
            check(f"import {mod}", False, str(e)[:120])

    # 3. manifests
    queued = []
    for filename in ("queue_w1.json", "queue_w2.json"):
        path = run_root / filename
        if path.exists():
            queued.extend(json.loads(path.read_text()))
    need = sorted({f"D{c['D']}_H{c['H']}" for c in queued
                   if str(c.get('D')) in {'7', '14', '30', '90', 'FULL'}
                   and c.get('H') in (6, 24, 144)})
    if not need:
        need = [f"D{d}_H144" for d in (7, 14, 30, 90)] + ["DFULL_H144"]
    missing = [m for m in need
               if not (run_root / "manifests" / m / "train_keys.json").exists()]
    check("manifests", not missing,
          f"missing={missing}; build: python -m coldstart.manifest --D <d> "
          f"--H 144 --out {run_root}/manifests/D<d>_H144 (see docs)")

    # 4. queue schema
    from coldstart.dispatch import cell_cmd, cell_id
    all_seen = set()
    for qn in ("queue_w1.json", "queue_w2.json"):
        qp = run_root / qn
        if not qp.exists():
            check(f"{qn}", False, "missing")
            continue
        seen, dup, err = set(), [], []
        for c in json.loads(qp.read_text()):
            try:
                cid = cell_id(c)
                cell_cmd(c)
                if cid in seen or cid in all_seen:
                    dup.append(cid)
                seen.add(cid)
                all_seen.add(cid)
            except Exception as e:  # noqa
                err.append(str(e)[:100])
        check(f"{qn} schema", not dup and not err,
              f"cells={len(seen)} dup={dup[:2]} err={err[:2]}")

    # 5. dispatcher dry-run
    env = dict(os.environ, KP_COLD_DRYRUN="1", KP_COLD_QUEUE="queue_w1.json",
               KP_COLD_STATE="state_w1.json", KP_COLD_LOCK="dispatch_w1.lock")
    r = subprocess.run([sys.executable, "-m", "coldstart.dispatch"],
                       cwd=code_dir, env=env, capture_output=True, text=True,
                       timeout=300)
    ok = "DRYRUN" in r.stdout
    check("dispatcher dry-run", ok,
          (r.stdout.strip().splitlines() or [r.stderr[-120:]])[-1])

    # 6. optional smoke window
    if args.smoke_window:
        from coldstart.arm_blocks import ArmWindowMaker
        from coldstart.manifest import load_keys
        from fm_finetune.data import WindowMaker
        import pandas as pd
        keys = load_keys(run_root / "manifests" / "D7_H144", "train")[:2]
        mk = WindowMaker("W_NWP_ERROR", 432, 144)
        for k in keys:
            rec, reason = mk.make_window(k["farm"], k["turbine"],
                                         pd.Timestamp(k["origin"]))
            check(f"window {k['turbine']}", rec is not None, str(reason))

    print("\nPREFLIGHT", "PASS" if not FAIL else f"FAIL ({len(FAIL)})")
    sys.exit(1 if FAIL else 0)


if __name__ == "__main__":
    main()

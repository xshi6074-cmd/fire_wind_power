"""Serial persistent queue for the cold-start grid on GPU7 (single card).

Semantics (Codex acceptance):
- resume-safe + adoption: an existing state.json is loaded; cells left
  "running" with a live child PID are adopted — the SAME process is polled
  to completion, then gated; nothing is re-launched while an adopted child
  is alive (single GPU, no concurrent dispatch). A dead child with
  gate-passing artifacts restores to done (never blindly re-run); a dead
  child without artifacts is re-queued.
- STOP file: stops launching new cells; status becomes "stopped"/"incomplete",
  never "done" with pending/blocked cells. While work is active the root
  status is "running".
- completion gates: train cells require the budget-versioned summary
  (budget_id, optimizer_steps, stop_reason, best_adapter, update/reload
  evidence); eval cells require score_val.json with n_windows==24775.
  Smoke artifacts live in __smoke dirs and never satisfy a gate.
- failures: one retry; then failed, and only dependents (adapter evals)
  are skipped; independent cells continue.
- the queue file is re-read before every launch so stages can be appended.
"""
import fcntl
import json
import os
import subprocess
import sys
import time
from functools import lru_cache
from pathlib import Path

RUN_ROOT = Path(os.environ.get("KP_COLD_RUN_ROOT",
                               "/data2/zian/kp_runs/coldstart-grid-20261129"))
CODE_DIR = Path(__file__).resolve().parent.parent
PYTHON = sys.executable
GPU = os.environ.get("KP_COLD_GPU", "7")
# worker parameterization (2026-12-01 two-GPU sharding): same code, same
# artifact root; each worker owns an independent queue/state/lock triple.
QUEUE_PATH = RUN_ROOT / os.environ.get("KP_COLD_QUEUE", "queue.json")
STATE_PATH = RUN_ROOT / os.environ.get("KP_COLD_STATE", "state.json")
LOCK_PATH = RUN_ROOT / os.environ.get("KP_COLD_LOCK", "dispatch.lock")
DRYRUN = os.environ.get("KP_COLD_DRYRUN") == "1"
SIBLING_STATES = [RUN_ROOT / name for name in
                  ("state.json", "state-gpu1.json", "state_w1.json", "state_w2.json")]
SIBLING_QUEUES = [RUN_ROOT / name for name in
                  ("queue.json", "queue-gpu1.json", "queue_w1.json", "queue_w2.json")]
N_VAL_WINDOWS = 24775
BUDGET_ID = "ep30p5min3cap30000"
STOP_REASONS = ("patience", "epoch_cap", "step_cap", "budget_cap")


def log(line):
    print(f"{time.strftime('%F %T')} {line}", flush=True)


def write_state(state):
    tmp = STATE_PATH.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, indent=1))
    tmp.replace(STATE_PATH)


def _wa_suffix(cell):
    out = f"__arm-{cell['wind_arm']}" if cell.get("wind_arm") else ""
    cl = cell.get("cleaning")
    if cl and cl != "original":
        out += f"__cl-{cl}"
    return out


def cell_id(cell):
    wa = _wa_suffix(cell)
    if cell["kind"] == "exp1":
        return f"exp1__{cell['target']}__{cell['bp']}__D{cell['D']}_H{cell['H']}"
    if cell["kind"] in ("powerA", "powerB"):
        return (f"{cell['base']}__{cell['kind']}__"
                f"D{cell['D']}_H{cell['H']}" + wa)
    if cell.get("base") == "timesfm3":
        if cell["kind"] == "train":
            return (f"timesfm3__{cell['arm']}__lora__{BUDGET_ID}__"
                    f"D{cell['D']}_H{cell['H']}" + wa)
        if cell.get("adapter"):
            return (f"timesfm3__{cell['arm']}__adapter__{BUDGET_ID}__"
                    f"D{cell['D']}_H{cell['H']}" + wa)
        return f"timesfm3__frozen__D{cell['D']}_H{cell['H']}" + wa
    if cell["kind"] == "train":
        kind = "lora" if cell.get("base") != "october_sp" else "train"
    elif cell["kind"] == "eval":
        kind = "adapter" if cell.get("adapter") else "frozen"
    else:
        kind = cell["kind"]
    if cell.get("base") != "october_sp" and \
            (cell["kind"] == "train" or cell.get("adapter")):
        return (f"{cell['base']}__{kind}__{BUDGET_ID}__"
                f"D{cell['D']}_H{cell['H']}" + wa)
    return f"{cell['base']}__{kind}__D{cell['D']}_H{cell['H']}" + wa


def train_run_dir(cell):
    suffix = _wa_suffix(cell)
    if cell["base"] == "october_sp":
        return RUN_ROOT / "runs" / (f"october_sp__D{cell['D']}_H{cell['H']}" + suffix)
    if cell["base"] == "timesfm3":
        return RUN_ROOT / "runs" / \
            (f"W_NWP_ERROR__timesfm3__{cell['arm']}__D{cell['D']}_H{cell['H']}"
             f"__{BUDGET_ID}" + suffix)
    return RUN_ROOT / "runs" / \
        (f"W_NWP_ERROR__{cell['base']}__attn_qkvo__D{cell['D']}_H{cell['H']}"
         f"__{BUDGET_ID}" + suffix)


def eval_dir(cell):
    suffix = _wa_suffix(cell)
    if cell["base"] == "october_sp":
        return RUN_ROOT / "eval" / (f"october_sp__D{cell['D']}_H{cell['H']}" + suffix)
    if cell["base"] == "timesfm3":
        if cell.get("adapter"):
            return RUN_ROOT / "eval" / \
                (f"W_NWP_ERROR__timesfm3__{cell['arm']}__D{cell['D']}_H{cell['H']}"
                 f"__{BUDGET_ID}" + suffix)
        return RUN_ROOT / "eval" / \
            (f"frozen__W_NWP_ERROR__timesfm3__D{cell['D']}_H{cell['H']}" + suffix)
    if cell.get("adapter"):
        return RUN_ROOT / "eval" / \
            (f"W_NWP_ERROR__{cell['base']}__attn_qkvo__D{cell['D']}_H{cell['H']}"
             f"__{BUDGET_ID}" + suffix)
    return RUN_ROOT / "eval" / \
        (f"frozen__W_NWP_ERROR__{cell['base']}__D{cell['D']}_H{cell['H']}" + suffix)


@lru_cache(maxsize=1)
def expected_report_windows():
    """The receiver's registered report population, with a legacy fallback."""
    ref = os.environ.get("KP_LABEL_REF")
    if not ref:
        return N_VAL_WINDOWS
    ref = Path(ref)
    metadata = ref.parent / "reference_meta.json"
    if metadata.exists():
        count = json.loads(metadata.read_text()).get("n_usable_windows")
        if count is not None:
            return int(count)
    import pandas as pd
    frame = pd.read_parquet(ref, columns=["farm", "turbine", "origin"])
    return len(frame.drop_duplicates())


def gate(cell):
    """Return (ok, detail). Formal artifacts only."""
    if cell["kind"] == "exp1":
        cid = cell_id(cell)
        sp = RUN_ROOT / "runs" / cid / "summary.json"
        if not sp.exists():
            return False, "missing summary.json"
        s = json.loads(sp.read_text())
        if not s.get("budget_id") or not s.get("best_epoch"):
            return False, "incomplete train summary"
        if not (RUN_ROOT / "runs" / cid / "model.pt").exists():
            return False, "missing model.pt"
        ep = RUN_ROOT / "eval" / cid / "score_val.json"
        if not ep.exists():
            return False, "missing score_val.json"
        sc = json.loads(ep.read_text())
        farms = sc.get("farms") or {}
        ok = set(farms) == {"Kelmarsh", "Penmanshiel"} and \
            all(f.get("n_points", 0) > 0 for f in farms.values())
        return (ok, "exp1 score ok") if ok else (False, "incomplete farms")
    if cell["kind"] == "train":
        if cell["base"] == "october_sp":
            mp = train_run_dir(cell) / "model.pt"
            if not mp.exists():
                return False, "missing model.pt"
            import torch
            ck = torch.load(mp, map_location="cpu", weights_only=False)
            hist = ck.get("history") or []
            ok = isinstance(ck.get("best_epoch"), int) and \
                ck["best_epoch"] >= 1 and len(hist) >= 1
            return (ok, f"best_epoch={ck.get('best_epoch')} "
                        f"epochs={len(hist)}") if ok else (False, "bad checkpoint")
        sp = train_run_dir(cell) / "summary.json"
        if not sp.exists():
            return False, "missing summary.json"
        s = json.loads(sp.read_text())
        if s.get("budget_id") != BUDGET_ID:
            return False, f"budget={s.get('budget_id')} != {BUDGET_ID}"
        if not s.get("optimizer_steps"):
            return False, "no optimizer_steps"
        if s.get("stop_reason") not in STOP_REASONS:
            return False, f"bad stop_reason={s.get('stop_reason')}"
        if not (train_run_dir(cell) / "best_adapter").exists():
            return False, "missing best_adapter"
        ev = s.get("update_reload_evidence") or {}
        if not ev.get("lora_modules_updated"):
            return False, "no update/reload evidence"
        return True, f"steps={s['optimizer_steps']} stop={s['stop_reason']} " \
                     f"best@{s['best']['epoch']}"
    if cell["kind"] in ("powerA", "powerB"):
        sp = eval_dir_power(cell) / "score_val.json"
        if not sp.exists():
            return False, "missing score_val.json"
        s = json.loads(sp.read_text())
        farms = s.get("farms") or {}
        ok = set(farms) == {"Kelmarsh", "Penmanshiel"} and             all(f.get("n_points", 0) > 0 for f in farms.values())
        return (ok, "power score ok") if ok else (False, "incomplete farms")
    sp = eval_dir(cell) / "score_val.json"
    if not sp.exists():
        return False, "missing score_val.json"
    s = json.loads(sp.read_text())
    expected = expected_report_windows()
    if s.get("n_windows") != expected:
        return False, f"n_windows={s.get('n_windows')} != {expected}"
    return True, f"n_windows={expected}"


def eval_dir_power(cell):
    return RUN_ROOT / "eval" / \
        (f"{cell['kind']}__{cell['base']}__D{cell['D']}_H{cell['H']}" + _wa_suffix(cell))


def pid_alive(pid):
    try:
        os.kill(pid, 0)
    except (ProcessLookupError, OverflowError, ValueError):
        return False
    except PermissionError:
        return True
    return True


def family_of(cell):
    if cell["kind"] == "exp1":
        return "exp1"
    if cell["kind"] in ("powerA", "powerB"):
        return cell["kind"]
    return str(cell.get("base"))


def failure_signature(log_path):
    try:
        tail = Path(log_path).read_bytes()[-4096:].decode(errors="replace")
    except OSError:
        return "no-log"
    lines = [l.strip() for l in tail.strip().splitlines() if l.strip()]
    for line in reversed(lines):
        if any(k in line for k in ("Error", "error", "assert", "Exception",
                                   "Traceback", "RuntimeError")):
            return line[:160]
    return (lines[-1][:160] if lines else "empty-log")


def record_failure(state, cell, log_path):
    """Family circuit-breaker: >=3 failures with the same signature in one
    family blocks the family's remaining pending cells instead of burning
    retries on every config (2026-11-30, the 28-cell missing-stats case)."""
    sig = failure_signature(log_path)
    fam = family_of(cell)
    circ = state.setdefault("circuit", {}).setdefault(fam, {})
    circ[sig] = circ.get(sig, 0) + 1
    if circ[sig] >= 3 and fam not in state.get("circuit_blocked", {}):
        state.setdefault("circuit_blocked", {})[fam] = \
            f"{sig} x{circ[sig]}"
        n = 0
        for cid2, info2 in state["cells"].items():
            if info2["status"] == "pending" and \
                    family_of(info2["cell"]) == fam:
                info2["status"] = "blocked"
                info2["reason"] = f"circuit-breaker {fam}: {sig}"
                n += 1
        log(f"circuit-breaker {fam}: '{sig}' x{circ[sig]}; blocked {n} "
            f"pending cells of this family (fix root cause, then reset)")


def depends_on(cell):
    if cell["kind"] == "eval" and cell.get("adapter"):
        twin = dict(cell, kind="train")
        twin.pop("adapter", None)
        return cell_id(twin)
    if cell["kind"] == "powerA":
        frozen = cell["base"].endswith("frozen")
        # october_sp has a single from-scratch eval cell per (D,H), recorded
        # as october_sp__frozen__D.. (no adapter concept); pointing at a
        # nonexistent __adapter__ twin left these 8 cells pending forever
        # (fixed 2026-12-01)
        adapter = (not frozen) and cell["base"] != "october_sp"
        twin = {"kind": "eval", "base": wind_base_of(cell),
                "D": 7 if frozen else cell["D"], "H": cell["H"],
                "adapter": adapter, "arm": "attn_qkvo"}
        if cell.get("wind_arm"):
            twin["wind_arm"] = cell["wind_arm"]
            twin["arm"] = "attn_qkvo"
        if cell.get("cleaning"):
            twin["cleaning"] = cell["cleaning"]
        return cell_id(twin)
    return None


def dep_done(state, dep_cid):
    """Cross-worker dependency check (2026-12-01 sharding): a dependency is
    satisfied if it is done in THIS worker's state, done in a sibling
    worker's state, or its same-root artifacts pass the gate directly.
    Nothing is re-run across workers."""
    info = state["cells"].get(dep_cid)
    if info and info["status"] == "done":
        return True
    for sp in SIBLING_STATES:
        if sp == STATE_PATH or not sp.exists():
            continue
        try:
            sib = json.loads(sp.read_text())
        except (OSError, json.JSONDecodeError):
            continue
        si = sib.get("cells", {}).get(dep_cid)
        if si and si.get("status") == "done":
            return True
    for qp in SIBLING_QUEUES:
        if not qp.exists():
            continue
        try:
            q = json.loads(qp.read_text())
        except (OSError, json.JSONDecodeError):
            continue
        for c in q:
            if cell_id(c) == dep_cid:
                ok, _ = gate(c)
                return ok
    return False


def dep_failed(state, dep_cid):
    for sp in [STATE_PATH] + SIBLING_STATES:
        if not sp.exists():
            continue
        try:
            s = json.loads(sp.read_text())
        except (OSError, json.JSONDecodeError):
            continue
        si = s.get("cells", {}).get(dep_cid)
        if si and si.get("status") in ("failed", "skipped"):
            return True
    return False


def wind_base_of(cell):
    """powerA reuses wind predictions: chronos2_lora -> chronos2 adapter eval."""
    mapping = {"chronos2_frozen": "chronos2", "chronos2_lora": "chronos2",
               "timesfm25_frozen": "timesfm25", "timesfm25_lora": "timesfm25",
               "october_sp": "october_sp"}
    return mapping[cell["base"]]


def cell_cmd(cell):
    if cell["kind"] == "exp1":
        return [PYTHON, "-m", "coldstart.power_diff", "cell",
                "--target", cell["target"], "--bp", cell["bp"],
                "--D", str(cell["D"]), "--H", str(cell["H"])]
    if cell["kind"] in ("powerA", "powerB"):
        return [PYTHON, "-m", "coldstart.power_route", cell["kind"][-1],
                "--model", cell["base"], "--D", str(cell["D"]),
                "--H", str(cell["H"])]
    if cell["base"] == "timesfm3":
        if cell["kind"] == "train":
            return [PYTHON, "-m", "coldstart.timesfm3_adapter", "train",
                    "--arm", cell["arm"], "--D", str(cell["D"]),
                    "--H", str(cell["H"])]
        cmd = [PYTHON, "-m", "coldstart.timesfm3_eval",
               "--D", str(cell["D"]), "--H", str(cell["H"])]
        if cell.get("adapter"):
            cmd += ["--arm", cell["arm"], "--adapter"]
        return cmd
    if cell["base"] == "october_sp":
        return [PYTHON, "-m", "coldstart.oct_cold", cell["kind"],
                "--D", str(cell["D"]), "--H", str(cell["H"])]
    if cell["kind"] == "train":
        return [PYTHON, "-m", "coldstart.train_lora", "--base", cell["base"],
                "--D", str(cell["D"]), "--H", str(cell["H"])]
    cmd = [PYTHON, "-m", "coldstart.eval_short", "--base", cell["base"],
           "--D", str(cell["D"]), "--H", str(cell["H"])]
    if cell.get("adapter"):
        cmd.append("--adapter")
    return cmd


def main():
    lock_fd = open(LOCK_PATH, "w")
    try:
        fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print("another dispatcher holds the lock; exiting", flush=True)
        sys.exit(2)
    if STATE_PATH.exists():
        state = json.loads(STATE_PATH.read_text())
        state["resumed"] = time.strftime("%F %T")
    else:
        state = {"started": time.strftime("%F %T"), "gpu": GPU, "cells": {}}
    cells = state["cells"]
    adopted = {}  # cid -> pid (children started by a previous dispatcher)
    for cid, info in list(cells.items()):
        status = info.get("status")
        if status == "done":
            ok, detail = gate(info["cell"])
            if not ok:
                info["status"] = "pending"
                log(f"re-queued {cid}: gate failed on resume ({detail})")
        elif status in ("running", "orphaned_running"):
            pid = info.get("pid")
            if pid and pid_alive(pid):
                adopted[cid] = pid
                info["status"] = "running"
                log(f"adopted {cid} pid={pid} (polled to completion)")
            else:
                ok, detail = gate(info["cell"])
                if ok:
                    info["status"] = "done"
                    info["finished"] = time.strftime("%F %T")
                    log(f"{cid} dead child, artifacts pass gate ({detail}); "
                        "restored done")
                else:
                    info["status"] = "pending"
                    log(f"re-queued {cid}: dead child, gate: {detail}")
    state["status"] = "running"
    # cells from older queue versions are probe/legacy artifacts: keep their
    # evidence but never re-run or count them as unfinished
    live_ids = {cell_id(c) for c in json.loads(QUEUE_PATH.read_text())}
    for cid, info in cells.items():
        if cid not in live_ids and info["status"] in ("pending", "failed"):
            info["status"] = "superseded"
            log(f"{cid} not in current queue; marked superseded (kept as "
                "probe evidence)")
    write_state(state)

    if DRYRUN:
        launchable = None
        n_pending = 0
        for cell in json.loads(QUEUE_PATH.read_text()):
            cid = cell_id(cell)
            info = cells.get(cid, {"status": "pending"})
            if info["status"] != "pending" or cell.get("blocked_reason"):
                continue
            n_pending += 1
            dep = depends_on(cell)
            if dep and not dep_done(state, dep):
                continue
            if launchable is None:
                launchable = (cid, " ".join(cell_cmd(cell)))
        print(f"DRYRUN gpu={GPU} queue={QUEUE_PATH.name} "
              f"state={STATE_PATH.name} lock={LOCK_PATH.name} "
              f"pending={n_pending} first_launchable={launchable}",
              flush=True)
        sys.exit(0)

    while True:
        # reap adopted children first (they occupy the GPU)
        for cid, pid in list(adopted.items()):
            if pid_alive(pid):
                continue
            info = cells[cid]
            ok, detail = gate(info["cell"])
            if ok:
                info["status"] = "done"
                log(f"{cid} adopted child finished, gate ok ({detail})")
            else:
                record_failure(state, info["cell"], info.get("log"))
                retries = info.get("retries", 0)
                if retries < 1:
                    info["retries"] = retries + 1
                    info["status"] = "pending"
                    log(f"{cid} adopted child died, gate: {detail}; retry once")
                else:
                    info["status"] = "failed"
                    log(f"{cid} adopted child died, gate: {detail}; FAILED")
            info["finished"] = time.strftime("%F %T")
            write_state(state)
            del adopted[cid]
        if adopted:
            state["status"] = "running"
            write_state(state)
            time.sleep(60)
            continue

        queue = json.loads(QUEUE_PATH.read_text())
        launched = False
        pending_any = False
        for cell in queue:
            cid = cell_id(cell)
            info = cells.get(cid, {"cell": cell, "status": "pending"})
            cells.setdefault(cid, info)
            if info.get("status") == "blocked" and not cell.get("blocked_reason") \
                    and "awaiting first-piece gate" in info.get("reason", ""):
                info["status"] = "pending"
                info.pop("reason", None)
                write_state(state)
            if cell.get("blocked_reason"):
                if info["status"] != "blocked":
                    info["status"] = "blocked"
                    info["reason"] = cell["blocked_reason"]
                    write_state(state)
                continue
            cb = state.get("circuit_blocked", {})
            if family_of(cell) in cb:
                if info["status"] != "blocked":
                    info["status"] = "blocked"
                    info["reason"] = (f"circuit-breaker {family_of(cell)}: "
                                      f"{cb[family_of(cell)]}")
                    write_state(state)
                continue
            if info["status"] in ("done", "failed", "skipped", "blocked"):
                continue
            dep = depends_on(cell)
            if dep and not dep_done(state, dep):
                if dep_failed(state, dep):
                    info["status"] = "skipped"
                    info["reason"] = f"dependency {dep} failed/skipped"
                    log(f"skipped {cid}: dependency {dep} failed/skipped")
                    write_state(state)
                else:
                    pending_any = True
                continue
            if (RUN_ROOT / "STOP").exists():
                pending_any = True
                continue
            log_path = RUN_ROOT / "logs" / f"{cid}.log"
            info.update({"status": "running", "log": str(log_path),
                         "launched": time.strftime("%F %T")})
            write_state(state)
            with open(log_path, "ab") as lf:
                env = dict(os.environ, CUDA_VISIBLE_DEVICES=GPU)
                if cell.get("wind_arm"):
                    env["KP_WIND_ARM"] = cell["wind_arm"]
                if cell.get("cleaning") and cell["cleaning"] != "original":
                    env["KP_CLEANING"] = cell["cleaning"]
                p = subprocess.Popen(cell_cmd(cell), cwd=CODE_DIR, stdout=lf,
                                     stderr=subprocess.STDOUT, env=env,
                                     start_new_session=True)
            info["pid"] = p.pid
            write_state(state)
            log(f"launched {cid} pid={p.pid}")
            rc = p.wait()
            ok, detail = gate(cell)
            if rc == 0 and ok:
                info["status"] = "done"
                log(f"{cid} done ({detail})")
            else:
                record_failure(state, cell, log_path)
                retries = info.get("retries", 0)
                if retries < 1:
                    info["retries"] = retries + 1
                    info["status"] = "pending"
                    log(f"{cid} rc={rc} gate: {detail}; retrying once")
                else:
                    info["status"] = "failed"
                    log(f"{cid} FAILED rc={rc} gate: {detail}")
            info["finished"] = time.strftime("%F %T")
            write_state(state)
            launched = True
            break  # re-read the queue after every transition
        if launched:
            state["status"] = "running"
            write_state(state)
            continue
        if not pending_any:
            break
        if (RUN_ROOT / "STOP").exists():
            state["status"] = "stopped"
            write_state(state)
            log("STOP present; dispatcher stopped with pending cells")
            sys.exit(3)
        time.sleep(60)

    unfinished = [c for c, v in cells.items()
                  if v["status"] not in ("done", "skipped", "blocked",
                                         "superseded")]
    blocked = [c for c, v in cells.items() if v["status"] == "blocked"]
    if unfinished:
        state["status"] = "failed"
    elif blocked:
        state["status"] = "incomplete"
    else:
        state["status"] = "done"
    state["finished"] = time.strftime("%F %T")
    write_state(state)
    log(f"dispatcher finished: {state['status']} "
        f"(unfinished={len(unfinished)} blocked={len(blocked)})")
    sys.exit(1 if unfinished else 0)


if __name__ == "__main__":
    main()

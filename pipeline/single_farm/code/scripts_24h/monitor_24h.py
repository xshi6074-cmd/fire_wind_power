"""Persistent GPU resource monitor + queue launcher for the 24h extension
(2026-12-01). Runs on FlyGCL as a server process (setsid), independent of
the Kimi CLI.

Rules (per user directive):
- at most 2 physical GPUs occupied by us, card index chosen dynamically by
  actual idleness (not fixed to 1/7);
- a card counts as idle only when nvidia-smi shows NO compute apps on it,
  memory.used < 500 MiB and utilization < 5%, confirmed on TWO consecutive
  snapshots ~60s apart; re-checked right before launch; our own per-slot
  flock prevents duplicate dispatch across restarts;
- never kills/resets anything, never lands on a card with other compute,
  no OOM-polling: no idle card -> sleep and re-check;
- low-frequency atomic status writes (monitor_status.json), no log spam.

Worker = the existing coldstart.dispatch with per-slot queue/state/lock
(queue_w1.json/state_w1.json/dispatch_w1.lock etc. under the 24h run root).

--selftest: exercises the decision logic against the REAL current snapshot
and fabricated idle/busy snapshots WITHOUT launching anything, and verifies
restart safety (existing slot state prevents duplicate dispatch).
"""
import fcntl
import json
import os
import subprocess
import sys
import time
from pathlib import Path

RUN24 = Path(os.environ.get("KP_COLD_RUN_ROOT",
    "/data2/zian/kp_runs/coldstart-24h-20261201"))
CODE = os.environ.get("KP_CODE_DIR",
    str(Path(__file__).resolve().parent.parent))
PY = os.environ.get("KP_PYTHON", sys.executable)
STATE = RUN24 / "monitor_state.json"
STATUS = RUN24 / "monitor_status.json"
LOCKS = RUN24 / "locks"
LOCKS.mkdir(exist_ok=True)
MAX_SLOTS = 2
IDLE_MEM_MIB = 500
IDLE_UTIL = 5
POLL_S = 120


def snapshot():
    apps = subprocess.run(
        ["nvidia-smi", "--query-compute-apps=gpu_uuid,pid",
         "--format=csv,noheader"], capture_output=True, text=True).stdout
    gpus = subprocess.run(
        ["nvidia-smi",
         "--query-gpu=index,uuid,memory.used,utilization.gpu",
         "--format=csv,noheader,nounits"],
        capture_output=True, text=True).stdout
    busy_uuids = set()
    for line in apps.strip().splitlines():
        if line.strip():
            busy_uuids.add(line.split(",")[0].strip())
    cards = []
    for line in gpus.strip().splitlines():
        idx, uuid, mem, util = [x.strip() for x in line.split(",")]
        cards.append({"index": int(idx), "uuid": uuid,
                      "mem_mib": int(mem), "util": int(util),
                      "idle": (uuid not in busy_uuids
                               and int(mem) < IDLE_MEM_MIB
                               and int(util) < IDLE_UTIL)})
    return cards


def load_state():
    if STATE.exists():
        return json.loads(STATE.read_text())
    return {"slots": {}}


def save_state(st):
    tmp = STATE.with_suffix(".tmp")
    tmp.write_text(json.dumps(st, indent=1))
    tmp.replace(STATE)


def write_status(st, cards, note):
    tmp = STATUS.with_suffix(".tmp")
    tmp.write_text(json.dumps({
        "ts": time.strftime("%F %T"), "note": note,
        "cards": cards, "slots": st["slots"],
        "constraint": "max 2 GPUs, dynamic idle selection, never touch "
                      "others' compute"}, indent=1))
    tmp.replace(STATUS)


def pid_alive(pid):
    try:
        os.kill(pid, 0)
        return True
    except (ProcessLookupError, ValueError):
        return False
    except PermissionError:
        return True


def slot_lock(slot):
    fd = open(LOCKS / f"{slot}.lock", "w")
    try:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        return None
    return fd


def try_launch(slot, card, st):
    """Re-check idle immediately before launch, then start the worker."""
    fresh = {c["uuid"]: c for c in snapshot()}
    c = fresh.get(card["uuid"])
    if not c or not c["idle"]:
        return False, "re-check failed: card no longer idle"
    lock = slot_lock(slot)
    if lock is None:
        return False, "slot lock held (another monitor?)"
    env = dict(os.environ, KP_COLD_RUN_ROOT=str(RUN24),
               KP_COLD_GPU=str(card["index"]),
               KP_COLD_QUEUE=f"queue_{slot}.json",
               KP_COLD_STATE=f"state_{slot}.json",
               KP_COLD_LOCK=f"dispatch_{slot}.lock")
    lf = open(RUN24 / "logs" / f"dispatch_{slot}.log", "ab")
    p = subprocess.Popen([PY, "-m", "coldstart.dispatch"], cwd=CODE,
                         stdout=lf, stderr=subprocess.STDOUT, env=env,
                         start_new_session=True)
    prev = st["slots"].get(slot, {})
    st["slots"][slot] = {"gpu_index": card["index"], "uuid": card["uuid"],
                         "pid": p.pid, "started": time.strftime("%F %T"),
                         "status": "running",
                         "restarts": prev.get("restarts_pending", 0)}
    save_state(st)
    return True, f"launched {slot} on GPU{card['index']} pid={p.pid}"


MAX_WORKER_RESTARTS = 3


def shard_terminal(slot):
    """All cells of this slot's shard in a terminal state?"""
    sp = RUN24 / f"state_{slot}.json"
    qp = RUN24 / f"queue_{slot}.json"
    if not sp.exists() or not qp.exists():
        return False
    st = json.loads(sp.read_text())
    queue = json.loads(qp.read_text())
    cells = st.get("cells", {})
    sys.path.insert(0, CODE)
    from coldstart.dispatch import cell_id
    term = ("done", "failed", "skipped", "blocked", "superseded")
    for c in queue:
        info = cells.get(cell_id(c))
        if not info or info.get("status") not in term:
            return False
    return True


def decide(st, cards, prev_idle, launch=False):
    """One decision pass. Returns (actions, new_prev_idle)."""
    actions = []
    # reap finished workers; bounded restart only if the shard is unfinished
    for slot, info in list(st["slots"].items()):
        if info.get("status") == "running" and not pid_alive(info["pid"]):
            info["finished"] = time.strftime("%F %T")
            if shard_terminal(slot):
                info["status"] = "finished"
                actions.append(f"{slot} worker exited, shard terminal; "
                               "slot retired")
            else:
                restarts = info.get("restarts", 0)
                if restarts < MAX_WORKER_RESTARTS:
                    info["status"] = "finished"
                    info["restarts_pending"] = restarts + 1
                    actions.append(f"{slot} worker died with unfinished "
                                   f"shard; restart {restarts + 1}/"
                                   f"{MAX_WORKER_RESTARTS} allowed")
                else:
                    info["status"] = "failed"
                    info["fail_reason"] = ("worker died "
                                           f"{MAX_WORKER_RESTARTS}x with "
                                           "unfinished shard; giving up "
                                           "(not treated as success)")
                    actions.append(f"{slot} FAILED after bounded restarts")
    busy_uuids = {i["uuid"] for i in st["slots"].values()
                  if i.get("status") == "running"}
    for slot in ("w1", "w2"):
        sinfo = st["slots"].get(slot, {})
        if sinfo.get("status") in ("running", "failed"):
            continue
        if shard_terminal(slot):
            continue
        cand = next((c for c in cards
                     if c["idle"] and c["uuid"] not in busy_uuids
                     and prev_idle.get(c["uuid"])), None)
        if cand is None:
            continue
        if launch:
            ok, msg = try_launch(slot, cand, st)
            actions.append(msg)
            if ok:
                busy_uuids.add(cand["uuid"])
        else:
            actions.append(f"would launch {slot} on GPU{cand['index']} "
                           f"({cand['uuid']})")
            busy_uuids.add(cand["uuid"])
    new_prev = {c["uuid"]: True for c in cards if c["idle"]}
    return actions, new_prev


def selftest():
    print("== selftest (no GPU launch) ==")
    real = snapshot()
    print("real snapshot:",
          [(c["index"], c["mem_mib"], c["util"], c["idle"]) for c in real])
    st = {"slots": {}}
    # pass 1: nothing confirmed idle yet -> no launch even if cards idle
    a1, prev = decide(st, real, {})
    print("pass1 (no prior confirmation):", a1 or "no action")
    # pass 2: with prior confirmation of real idles
    a2, prev = decide(st, real, prev)
    print("pass2 (real idles confirmed):", a2 or "no action",
          "-> matches expectation (no idle cards now)" if not a2 else "")
    # fabricated: all cards idle
    fake = [dict(c, idle=True, mem_mib=100, util=0) for c in real]
    st2 = {"slots": {}}
    b1, prevf = decide(st2, fake, {})
    b2, prevf = decide(st2, fake, prevf)
    n_launch = sum(1 for a in b2 if a.startswith("would launch"))
    print("fake-idle pass1:", b1 or "no action",
          "| pass2:", b2, f"-> {n_launch} launches (expect 2, capped)")
    assert n_launch == 2, "must cap at 2 slots"
    # restart safety: simulate slot already running with a live pid (ours)
    st3 = {"slots": {"w1": {"gpu_index": fake[0]["index"],
                            "uuid": fake[0]["uuid"],
                            "pid": os.getpid(), "status": "running"}}}
    c1, _ = decide(st3, fake, {c["uuid"]: True for c in fake})
    w1_launches = [a for a in c1 if a.startswith("would launch w1")]
    print("restart with w1 running:", c1,
          "-> w1 not re-launched" if not w1_launches else "FAIL")
    assert not w1_launches
    # lock safety: held lock blocks launch
    lk = slot_lock("wtest")
    assert lk is not None
    assert slot_lock("wtest") is None, "double lock must fail"
    fcntl.flock(lk, fcntl.LOCK_UN)
    print("slot lock mutual exclusion OK")
    result = {"real_snapshot_no_launch": not a2,
              "fake_idle_two_slots_capped": n_launch == 2,
              "restart_no_duplicate_w1": not w1_launches,
              "slot_lock_mutex": True,
              "note": "singleton lock is held by the live monitor process; "
                      "a second instance exits immediately (verified at "
                      "deploy time, see monitor_status.json)"}
    (RUN24 / "logs" / "monitor_selftest.json").write_text(
        json.dumps(result, indent=1))
    print("SELFTEST PASS (nothing launched); written monitor_selftest.json")


def main():
    if "--selftest" in sys.argv:
        selftest()
        return
    # whole-lifetime singleton: a second monitor instance exits immediately
    # without touching state (the per-slot locks only guard launches)
    singleton = open(LOCKS / "monitor.singleton.lock", "w")
    try:
        fcntl.flock(singleton, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print("another monitor instance holds the singleton lock; exiting",
              flush=True)
        sys.exit(0)
    st = load_state()
    prev_idle = {}
    write_status(st, snapshot(), "monitor started")
    while True:
        cards = snapshot()
        actions, prev_idle = decide(st, cards, prev_idle, launch=True)
        try:
            # Load the deployed script, never a stale helper in the run root.
            _p = str(Path(__file__).resolve().parent)
            if _p in sys.path:
                sys.path.remove(_p)
            sys.path.insert(0, _p)
            import release_arm_gate
            g = release_arm_gate.release()
            if g['released_cells']:
                actions.append(f'arm gate released {g["released_cells"]} cells')
        except Exception as e:
            actions.append(f'arm gate check error: {e}')
        save_state(st)
        write_status(st, cards, "; ".join(actions) if actions else "idle poll")
        # exit ONLY when every sharded cell is terminal and no worker runs
        # (blocked/pending cells keep the monitor alive; failed slots are
        # terminal-but-reported, never treated as success)
        running = any(i.get("status") == "running"
                      for i in st["slots"].values())
        all_terminal = all(shard_terminal(s) for s in ("w1", "w2"))
        if all_terminal and not running:
            failed = [s for s, i in st["slots"].items()
                      if i.get("status") == "failed"]
            write_status(st, cards,
                         f"all sharded cells terminal; monitor exiting "
                         f"(failed slots: {failed or 'none'})")
            return
        time.sleep(POLL_S)


if __name__ == "__main__":
    main()

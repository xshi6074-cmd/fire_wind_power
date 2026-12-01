"""Single-instance dispatcher: three seeds concurrently on GPU5/6/7.

Waits until the assigned GPU has >= MIN_FREE_MIB free before starting each
seed's training (polled every POLL_S). Persistent: sleeps and retries rather
than switching GPUs. Writes state.json and per-seed logs under RUN_DIR.
Stop by creating RUN_DIR/STOP.
"""
import fcntl
import json
import os
import subprocess
import sys
import time
from pathlib import Path

RUN_DIR = Path(os.environ.get("KP_OCT_RUN_DIR",
                              "/data2/zian/kp_runs/october-supplement-20261128"))
CODE_DIR = Path(__file__).resolve().parent.parent
PYTHON = "/data2/zian/miniconda3/envs/flygcl/bin/python"
PLAN = [(42, "5"), (43, "6"), (44, "7")]
MIN_FREE_MIB = 4096
POLL_S = 120


def gpu_free_mib(gpu):
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=memory.free", "--format=csv,noheader,nounits",
         "-i", gpu], text=True).strip()
    return int(out)


def state_path():
    return RUN_DIR / "state.json"


def write_state(state):
    tmp = state_path().with_suffix(".tmp")
    tmp.write_text(json.dumps(state, indent=1))
    tmp.replace(state_path())


def log(line):
    print(f"{time.strftime('%F %T')} {line}", flush=True)


def main():
    lock_fd = open(RUN_DIR / "dispatch.lock", "w")
    try:
        fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print("another dispatcher holds the lock; exiting", flush=True)
        sys.exit(2)
    state = {"started": time.strftime("%F %T"), "seeds": {}}
    procs = {}
    pending = list(PLAN)
    write_state(state)
    while pending or procs:
        if (RUN_DIR / "STOP").exists():
            log("STOP file found; not launching new seeds")
            pending = []
        for seed, gpu in list(pending):
            try:
                free = gpu_free_mib(gpu)
            except Exception as exc:  # nvidia-smi hiccup: keep waiting
                log(f"seed{seed} gpu{gpu} query failed: {exc}")
                continue
            if free < MIN_FREE_MIB:
                continue
            log_path = RUN_DIR / "logs" / f"seed{seed}.log"
            lf = open(log_path, "ab")
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu)
            p = subprocess.Popen(
                [PYTHON, "-m", "october_supplement.train_eval", "train",
                 "--seed", str(seed)],
                cwd=CODE_DIR, stdout=lf, stderr=subprocess.STDOUT, env=env,
                start_new_session=True)
            procs[p.pid] = (seed, gpu, p, lf)
            state["seeds"][str(seed)] = {
                "gpu": gpu, "pid": p.pid, "log": str(log_path),
                "status": "running", "launched": time.strftime("%F %T")}
            write_state(state)
            log(f"launched seed{seed} on gpu{gpu} pid={p.pid} free={free}MiB")
            pending.remove((seed, gpu))
        for pid, (seed, gpu, p, lf) in list(procs.items()):
            rc = p.poll()
            if rc is None:
                continue
            lf.close()
            status = "done" if rc == 0 else f"failed(rc={rc})"
            state["seeds"][str(seed)]["status"] = status
            state["seeds"][str(seed)]["finished"] = time.strftime("%F %T")
            write_state(state)
            log(f"seed{seed} gpu{gpu} pid={pid} {status}")
            del procs[pid]
        if pending or procs:
            time.sleep(POLL_S)
    failed = [s for s, v in state["seeds"].items()
              if not v["status"] == "done"]
    state["status"] = "failed" if failed else "done"
    write_state(state)
    log(f"dispatcher finished: {state['status']}")
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()

"""Persistent single-job evaluation dispatcher for the full validation run.

Serial over one GPU (default GPU3, co-card): before each job it checks free
memory against a threshold, takes a project lock, runs `cli eval-export`,
and records status in full_eval/dispatch_state.json with a heartbeat. A STOP
file halts new dispatches (running job finishes naturally); deleting it and
restarting resumes from the first non-done target. flock singleton prevents
duplicates. No retraining: targets are frozen bases or saved adapters only.
"""

import fcntl
import json
import os
import subprocess
import sys
import time
from pathlib import Path

PY = "/data2/zian/miniconda3/envs/flygcl/bin/python"
RUN_DIR = Path(os.environ.get("KP_RUN_DIR", "/data2/zian/kp_runs/fm-finetune-20261126-share3"))
CODE_DIR = Path(__file__).resolve().parent.parent
GPU = int(os.environ.get("KP_EVAL_GPU", "3"))
MEM_FREE_MIB = int(os.environ.get("KP_EVAL_MEM_FREE_MIB", "14336"))
BATCH_SIZE = int(os.environ.get("KP_EVAL_BATCH_SIZE", "16"))

from fm_finetune.full_eval import all_targets, eval_root  # noqa: E402


def gpu_free_mib(gpu):
    out = subprocess.run(
        ["nvidia-smi", f"--id={gpu}",
         "--query-gpu=memory.used,memory.total", "--format=csv,noheader,nounits"],
        capture_output=True, text=True, check=True).stdout.strip()
    used, total = (int(x) for x in out.split(","))
    return total - used


class Dispatcher:
    def __init__(self):
        self.root = eval_root(RUN_DIR)
        self.root.mkdir(parents=True, exist_ok=True)
        self.state_path = self.root / "dispatch_state.json"
        self.log_path = self.root / "dispatch.log"
        self.stop_path = self.root / "STOP"
        self.pid_path = self.root / "dispatch.pid"
        self.state = {"targets": {}, "started_utc": None, "heartbeat_utc": None,
                      "gpu": GPU, "mem_free_threshold_mib": MEM_FREE_MIB}
        if self.state_path.exists():
            self.state = json.loads(self.state_path.read_text())

    def log(self, msg):
        line = f"{time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())} {msg}"
        with self.log_path.open("a") as fh:
            fh.write(line + "\n")
        print(line, flush=True)

    def save(self):
        self.state["heartbeat_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        self.state_path.write_text(json.dumps(self.state, indent=1))

    def status_of(self, target):
        return self.state["targets"].get(target, {}).get("status", "pending")

    def run_target(self, target):
        entry = {"status": "running", "pid": None,
                 "start_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
        env = dict(os.environ)
        env["CUDA_VISIBLE_DEVICES"] = str(GPU)
        env["HF_HUB_OFFLINE"] = "1"
        env["KP_RUN_DIR"] = str(RUN_DIR)
        if "KP_GIT_HEAD" not in env:
            try:
                env["KP_GIT_HEAD"] = subprocess.run(
                    ["git", "rev-parse", "HEAD"], cwd=CODE_DIR,
                    capture_output=True, text=True, check=True).stdout.strip()
            except Exception:
                pass
        log_file = (self.root / "logs" / f"{target}.stdout.log")
        log_file.parent.mkdir(parents=True, exist_ok=True)
        fh = log_file.open("a")
        proc = subprocess.Popen(
            [PY, "-m", "fm_finetune.cli", "eval-export", target,
             "--device", "cuda", "--batch-size", str(BATCH_SIZE)],
            cwd=CODE_DIR, env=env, stdout=fh, stderr=subprocess.STDOUT)
        entry["pid"] = proc.pid
        self.state["targets"][target] = entry
        self.save()
        self.log(f"dispatched {target} pid={proc.pid} gpu={GPU}")
        rc = proc.wait()
        fh.close()
        entry["exit"] = rc
        entry["end_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        score_path = self.root / "scores" / f"{target}.json"
        if rc == 0 and score_path.exists():
            entry["status"] = "done"
        else:
            entry["status"] = "failed"
        self.state["targets"][target] = entry
        self.save()
        self.log(f"finished {target} rc={rc} status={entry['status']}")
        return entry["status"] == "done"

    def loop(self):
        self.state["started_utc"] = self.state.get("started_utc") or \
            time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        self.save()
        for target in all_targets():
            if self.stop_path.exists():
                self.log("STOP file present; halting new dispatches")
                break
            if self.status_of(target) == "done":
                continue
            free = gpu_free_mib(GPU)
            while free < MEM_FREE_MIB:
                if self.stop_path.exists():
                    self.log("STOP file present while waiting for free memory; halting")
                    return
                self.log(f"GPU{GPU} free {free} MiB < {MEM_FREE_MIB}; waiting 120s")
                time.sleep(120)
                self.save()
                free = gpu_free_mib(GPU)
            self.run_target(target)
        self.save()
        self.log("dispatcher loop ended")


def main():
    root = eval_root(RUN_DIR)
    root.mkdir(parents=True, exist_ok=True)
    pid_path = root / "dispatch.pid"
    fh = pid_path.open("w")
    try:
        fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print("another dispatcher holds the lock; exiting", file=sys.stderr)
        sys.exit(2)
    fh.write(str(os.getpid()))
    fh.flush()
    Dispatcher().loop()


if __name__ == "__main__":
    main()

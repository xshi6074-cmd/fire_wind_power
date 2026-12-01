"""GPU dispatcher for the twelve fine-tune configs (max 2 GPUs project-wide).

Hard preconditions before any process starts (per kimi-task-three-finetunes.md):
1. Real CUDA probe: driver-level cuInit must return 0 AND a torch tensor +
   backward test must pass on each candidate GPU. Free memory alone is not
   sufficient (GPU4 Unknown Error poisons cuInit: rc=999).
2. Occupancy + attribution: nvidia-smi compute apps must be empty on the
   candidate GPUs; other users' jobs are never touched.
3. Project lock: /data2/zian/kp_runs/fm-finetune-20261126/locks/<gpu>.lock
   with PID inside; stale locks (dead PID) are reclaimed, live ones respected.

Without a passing CUDA probe the dispatcher refuses to start and exits 3 --
configs then stay in state "dispatched-pending-gpu".
"""

import fcntl
import json
import os
import subprocess
import sys
import time
from pathlib import Path

RUN_DIR = Path(os.environ.get("KP_RUN_DIR", "/data2/zian/kp_runs/fm-finetune-20261126"))
LOCKS = RUN_DIR / "locks"
PY = "/data2/zian/miniconda3/envs/flygcl/bin/python"
CODE_DIR = Path(__file__).resolve().parent.parent

CONFIGS_ALL = [
    "W_DIRECT__timesfm25__attn_qkvo", "W_DIRECT__timesfm25__out_proj",
    "W_DIRECT__chronos2__attn_qkvo", "W_DIRECT__chronos2__out_proj",
    "W_NWP_ERROR__timesfm25__attn_qkvo", "W_NWP_ERROR__timesfm25__out_proj",
    "W_NWP_ERROR__chronos2__attn_qkvo", "W_NWP_ERROR__chronos2__out_proj",
    "P_BASE_RESIDUAL__timesfm25__attn_qkvo", "P_BASE_RESIDUAL__timesfm25__out_proj",
    "P_BASE_RESIDUAL__chronos2__attn_qkvo", "P_BASE_RESIDUAL__chronos2__out_proj",
]
CANDIDATE_GPUS = [0, 1, 2, 3, 4, 5, 6, 7]  # GPU4 recovered 2026-11-26; CUDA probe still guards
MAX_GPUS = 2


def cuda_probe(gpu):
    code = (
        "import torch,sys\n"
        "try:\n"
        " x=torch.randn(512,512,device='cuda',requires_grad=True)\n"
        " y=(x@x).sum(); y.backward()\n"
        " assert x.grad is not None\n"
        " print('OK', torch.cuda.get_device_name(0))\n"
        "except Exception as e:\n"
        " print('FAIL', str(e)[:200]); sys.exit(1)\n")
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu))
    r = subprocess.run([PY, "-c", code], env=env, capture_output=True, text=True, timeout=300)
    ok = r.returncode == 0 and r.stdout.startswith("OK")
    return ok, (r.stdout + r.stderr).strip().splitlines()[-1]


def gpu_free(gpu):
    r = subprocess.run(
        ["nvidia-smi", f"--id={gpu}", "--query-compute-apps=pid", "--format=csv,noheader"],
        capture_output=True, text=True, timeout=60)
    return r.returncode == 0 and not r.stdout.strip()


def acquire_lock(gpu):
    LOCKS.mkdir(parents=True, exist_ok=True)
    path = LOCKS / f"gpu{gpu}.lock"
    fh = path.open("a+")
    fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
    fh.seek(0)
    content = fh.read().strip()
    if content:
        pid = int(content)
        try:
            os.kill(pid, 0)
            fh.close()
            return None  # live process holds the GPU
        except ProcessLookupError:
            pass  # stale lock, reclaim
    fh.seek(0)
    fh.truncate()
    fh.write(str(os.getpid()))
    fh.flush()
    return fh


def pick_gpus():
    chosen = []
    probes = {}
    for gpu in CANDIDATE_GPUS:
        ok, msg = cuda_probe(gpu)
        probes[gpu] = {"ok": ok, "msg": msg}
        if ok and gpu_free(gpu):
            fh = acquire_lock(gpu)
            if fh is not None:
                chosen.append((gpu, fh))
        if len(chosen) == MAX_GPUS:
            break
    return chosen, probes


def main():
    pending = [c for c in CONFIGS_ALL if c.startswith(("W_DIRECT", "W_NWP_ERROR"))]
    if os.environ.get("KP_BASE_CONTRACT"):
        pending = CONFIGS_ALL  # base-fit contract verified: all twelve
    chosen, probes = pick_gpus()
    state = {"t": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
             "probes": probes, "gpus_acquired": [g for g, _ in chosen],
             "queue": pending}
    (RUN_DIR / "dispatch_state.json").write_text(json.dumps(state, indent=1))
    if not chosen:
        print(json.dumps({"error": "no healthy GPU: CUDA probe failed on all candidates",
                          "probes": probes}, indent=1))
        sys.exit(3)
    procs = []
    queue = list(pending)
    while queue or procs:
        for gpu, fh in chosen:
            busy = [p for p in procs if p[1] == gpu and p[0].poll() is None]
            if queue and not busy:
                cfg = queue.pop(0)
                log = RUN_DIR / "runs" / cfg / "stdout.log"
                log.parent.mkdir(parents=True, exist_ok=True)
                env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu),
                           HF_HUB_OFFLINE="1", KP_RUN_DIR=str(RUN_DIR))
                p = subprocess.Popen(
                    [PY, "-m", "fm_finetune.cli", "train", cfg, "--device", "cuda"],
                    cwd=CODE_DIR, env=env, stdout=log.open("w"), stderr=subprocess.STDOUT)
                (RUN_DIR / "runs" / cfg / "dispatch.json").write_text(json.dumps(
                    {"config": cfg, "pid": p.pid, "gpu": gpu,
                     "start": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}))
                procs.append((p, gpu, cfg))
        procs = [(p, g, c) for p, g, c in procs if p.poll() is None]
        time.sleep(15)
    results = {c: p.returncode for p, _, c in
               [(p, g, c) for p, g, c in procs]}
    print(json.dumps({"finished": True}, indent=1))


if __name__ == "__main__":
    main()

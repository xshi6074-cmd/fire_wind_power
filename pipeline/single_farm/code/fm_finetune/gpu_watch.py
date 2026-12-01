"""Persistent GPU watcher/queue for the twelve-config K&P fine-tune run.

Runs as a single detached daemon (setsid + nohup, survives SSH disconnect;
singleton enforced by an flock on watch.pid -- never start a second watcher).
Every INTERVAL_S seconds it:
  1. reaps finished training processes (records exit codes, rotates failed
     logs to stdout.attemptN.log, limited retries with MAX_ATTEMPTS),
  2. checks adopted orphan trainings (started before a watcher restart):
     they keep running untouched, count toward MAX_GPUS, and are never
     re-dispatched while their PID is alive,
  3. refuses any dispatch unless the common manifest passed verify-manifest
     (manifest/manifest_verified.json with matching code/config fingerprint),
  4. picks candidate GPUs (GPU4 included again after its 2026-11-26 recovery;
     the real CUDA probe still guards against a cuInit relapse) that have no
     compute processes, low memory and low utilization -- in SHARE_MODE
     (env KP_SHARE_MODE=1, user-authorized co-card 2026-11-26) the idle gate
     is replaced by a free-memory margin: dispatch is allowed alongside
     other tenants when free memory >= KP_SHARE_MEM_FREE_MIB,
  5. takes the project lock, re-checks occupancy, then runs a real CUDA
     tensor + backward probe -- free memory alone is never enough,
  6. dispatches the next pending config, at most MAX_GPUS project-wide
     (running + alive orphans combined).

Env overrides: KP_WATCH_INTERVAL (s), KP_MAX_GPUS, KP_CANDIDATE_GPUS
(comma list), KP_SHARE_MODE=1, KP_SHARE_MEM_FREE_MIB (min free MiB to
dispatch in share mode; default 14336 -- measured single-config peak on
GPU3 was ~12.5 GiB during the 2026-11-26 smoke, so 14 GiB keeps ~1.5 GiB
margin for the co-tenant). Defaults preserve the original idle-only
all-GPU behaviour.

Wind configs are always queued; P_BASE_RESIDUAL configs are queued only when
RUN_DIR/contract_verified.json exists and KP_BASE_CONTRACT is set. A config
is done only when runs/<cfg>/summary.json exists -- CPU smoke adapters live
in smoke/ and are never mistaken for training output. Crashes keep their
diagnostics; a GPU whose probe fails is skipped for GPU_COOLDOWN_S.
Stop file: touch RUN_DIR/gpu_watch/STOP -- no new dispatches, running jobs
finish, watcher exits. State is written to gpu_watch/state.json each cycle.
"""

import fcntl
import json
import os
import subprocess
import sys
import time
from pathlib import Path

RUN_DIR = Path(os.environ.get("KP_RUN_DIR", "/data2/zian/kp_runs/fm-finetune-20261126"))
WATCH_DIR = RUN_DIR / "gpu_watch"
STATE_PATH = WATCH_DIR / "state.json"
LOG_PATH = WATCH_DIR / "watch.log"
PID_PATH = WATCH_DIR / "watch.pid"
STOP_PATH = WATCH_DIR / "STOP"
CONTRACT_MARKER = RUN_DIR / "contract_verified.json"

PY = "/data2/zian/miniconda3/envs/flygcl/bin/python"
CODE_DIR = Path(__file__).resolve().parent.parent
INTERVAL_S = int(os.environ.get("KP_WATCH_INTERVAL", "180"))
MAX_GPUS = int(os.environ.get("KP_MAX_GPUS", "2"))
MAX_ATTEMPTS = 3
GPU_COOLDOWN_S = 3600
CANDIDATE_GPUS = [int(x) for x in os.environ.get(
    "KP_CANDIDATE_GPUS", "0,1,2,3,4,5,6,7").split(",")]  # GPU4 recovered 2026-11-26; CUDA probe still guards
MEM_FREE_MIB = 2000   # require less than this used
UTIL_FREE_PCT = 10    # require less than this utilization
SHARE_MODE = os.environ.get("KP_SHARE_MODE") == "1"
SHARE_MEM_FREE_MIB = float(os.environ.get("KP_SHARE_MEM_FREE_MIB", "14336"))

sys.path.insert(0, str(CODE_DIR))

from fm_finetune import configs as C  # noqa: E402
from fm_finetune import data as D  # noqa: E402
from fm_finetune.dispatch import acquire_lock, cuda_probe  # noqa: E402

WIND_CONFIGS = [c["config_id"] for c in C.CONFIGS if c["block"].startswith("W_")]
POWER_CONFIGS = [c["config_id"] for c in C.CONFIGS if c["block"].startswith("P_")]
MANIFEST_VERIFIED = RUN_DIR / "manifest" / "manifest_verified.json"


def utcnow():
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())


def log(msg):
    line = f"{utcnow()} {msg}"
    with LOG_PATH.open("a") as fh:
        fh.write(line + "\n")


def write_state(state):
    tmp = STATE_PATH.with_suffix(".tmp")
    tmp.write_text(json.dumps(state, indent=1))
    tmp.replace(STATE_PATH)


def gpu_snapshot(gpu):
    """(free, detail). Default: no compute apps, little memory, low util.
    Share mode (user-authorized co-card): free memory margin only; other
    tenants' processes are expected and left untouched."""
    r = subprocess.run(
        ["nvidia-smi", f"--id={gpu}",
         "--query-gpu=memory.used,memory.total,utilization.gpu",
         "--format=csv,noheader,nounits"],
        capture_output=True, text=True, timeout=60)
    if r.returncode != 0:
        return False, f"nvidia-smi rc={r.returncode}"
    mem_used, mem_total, util = [float(x) for x in r.stdout.strip().split(",")]
    apps = subprocess.run(
        ["nvidia-smi", f"--id={gpu}", "--query-compute-apps=pid",
         "--format=csv,noheader"],
        capture_output=True, text=True, timeout=60)
    n_apps = len([ln for ln in apps.stdout.splitlines() if ln.strip()]) if apps.returncode == 0 else -1
    detail = {"mem_used_mib": mem_used, "mem_total_mib": mem_total,
              "util_pct": util, "compute_apps": n_apps}
    if SHARE_MODE:
        free = n_apps >= 0 and (mem_total - mem_used) >= SHARE_MEM_FREE_MIB
    else:
        free = n_apps == 0 and mem_used < MEM_FREE_MIB and util < UTIL_FREE_PCT
    return free, detail


def config_done(cfg):
    return (RUN_DIR / "runs" / cfg / "summary.json").exists()


class Watcher:
    def __init__(self):
        self.state = {
            "watcher_pid": os.getpid(),
            "started": utcnow(),
            "interval_s": INTERVAL_S,
            "max_gpus": MAX_GPUS,
            "candidate_gpus": CANDIDATE_GPUS,
            "share_mode": SHARE_MODE,
            "share_mem_free_mib": SHARE_MEM_FREE_MIB if SHARE_MODE else None,
            "configs": {c: {"status": "pending", "attempts": 0, "runs": []}
                        for c in WIND_CONFIGS + POWER_CONFIGS},
            "gpus": {},
            "gpu_cooldown_until": {},
            "last_check": None,
        }
        self.running = []  # dicts: proc, gpu, cfg, attempt, lock_fh, log_fh
        self.orphans = []  # dicts: cfg, gpu, pid, attempt -- alive trainings
                           # started before a watcher restart; never re-dispatched
        self._last_gate = None
        self._load_persisted()

    @staticmethod
    def _pid_alive_for(pid, cfg):
        """True only if pid exists AND still looks like our training process
        (guards against PID reuse by an unrelated process)."""
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return False
        except PermissionError:
            return True  # alive, owned by someone else: treat as alive
        try:
            cmdline = Path(f"/proc/{pid}/cmdline").read_bytes().replace(b"\0", b" ").decode()
            return "fm_finetune.cli" in cmdline and f" {cfg} " in f" {cmdline} "
        except OSError:
            return True  # /proc unreadable: trust the kill probe

    @staticmethod
    def _dispatch_pid(cfg):
        path = RUN_DIR / "runs" / cfg / "dispatch.json"
        if path.exists():
            try:
                return json.loads(path.read_text()).get("pid")
            except (OSError, json.JSONDecodeError):
                return None
        return None

    def _load_persisted(self):
        if STATE_PATH.exists():
            try:
                old = json.loads(STATE_PATH.read_text())
                prev = {}
                for r in old.get("running", []) + old.get("orphans", []):
                    prev[r["cfg"]] = r
                for cfg, entry in old.get("configs", {}).items():
                    if cfg in self.state["configs"]:
                        self.state["configs"][cfg] = entry
                for cfg, entry in self.state["configs"].items():
                    if entry.get("status") not in ("running", "orphan_running"):
                        continue
                    info = prev.get(cfg, {})
                    pid = info.get("pid") or self._dispatch_pid(cfg)
                    gpu = info.get("gpu")
                    if pid and self._pid_alive_for(pid, cfg):
                        entry["status"] = "orphan_running"
                        self.orphans.append({"cfg": cfg, "gpu": gpu, "pid": pid,
                                             "attempt": entry["attempts"]})
                        log(f"recovered {cfg}: training pid={pid} gpu={gpu} alive at "
                            "watcher restart; adopted as orphan, no re-dispatch")
                    elif config_done(cfg):
                        entry["status"] = "done"
                        log(f"recovered {cfg}: summary.json present -> done")
                    else:
                        entry["status"] = "retry"
                        log(f"recovered {cfg}: previous training gone without "
                            "summary -> retry")
            except Exception as exc:  # corrupted state: start fresh, keep old
                STATE_PATH.replace(STATE_PATH.with_suffix(".corrupt.json"))
                log(f"persisted state unreadable ({exc}); starting fresh")

    def check_orphans(self):
        """Adopted orphans are never re-dispatched; they finish on their own
        and summary.json marks them done. A dead orphan without summary goes
        back to retry."""
        still = []
        for o in self.orphans:
            entry = self.state["configs"][o["cfg"]]
            if config_done(o["cfg"]):
                entry["status"] = "done"
                entry["runs"].append({"attempt": o["attempt"], "pid": o["pid"],
                                      "gpu": o["gpu"], "exit": 0, "end": utcnow(),
                                      "note": "adopted orphan finished"})
                log(f"done {o['cfg']} gpu{o['gpu']} pid={o['pid']} (adopted orphan)")
                continue
            if self._pid_alive_for(o["pid"], o["cfg"]):
                still.append(o)
                continue
            entry["status"] = "retry" if entry["attempts"] < MAX_ATTEMPTS else "failed"
            log(f"orphan {o['cfg']} pid={o['pid']} exited without summary "
                f"-> {entry['status']}")
        self.orphans = still

    def manifest_gate(self):
        """None when dispatching is allowed, else the blocking reason. No
        config may start before the common three-block manifest is built and
        verified against the current code/config fingerprint."""
        if not MANIFEST_VERIFIED.exists():
            return "manifest not verified (run `manifest --blocks all` then `verify-manifest`)"
        try:
            marker = json.loads(MANIFEST_VERIFIED.read_text())
        except (OSError, json.JSONDecodeError) as exc:
            return f"manifest marker unreadable ({exc}); rerun verify-manifest"
        if marker.get("fingerprint") != D.manifest_fingerprint(C.SHARED, C.BLOCKS):
            return "manifest fingerprint mismatch (code/config changed); rebuild + verify"
        return None

    def queue(self):
        """Ordered pending configs; power only after verified contract;
        nothing at all before the verified common manifest."""
        if self.manifest_gate() is not None:
            return []
        queue = list(WIND_CONFIGS)
        if CONTRACT_MARKER.exists() and os.environ.get("KP_BASE_CONTRACT"):
            queue += POWER_CONFIGS
        out = []
        for cfg in queue:
            entry = self.state["configs"][cfg]
            if config_done(cfg):
                entry["status"] = "done"
            elif entry["status"] in ("pending", "retry") and entry["attempts"] < MAX_ATTEMPTS:
                out.append(cfg)
        return out

    def reap(self):
        still = []
        for job in self.running:
            rc = job["proc"].poll()
            if rc is None:
                still.append(job)
                continue
            entry = self.state["configs"][job["cfg"]]
            run_dir = RUN_DIR / "runs" / job["cfg"]
            stdout_log = run_dir / "stdout.log"
            record = {"attempt": job["attempt"], "pid": job["proc"].pid,
                      "gpu": job["gpu"], "exit": rc, "end": utcnow()}
            if rc == 0 and config_done(job["cfg"]):
                entry["status"] = "done"
                log(f"done {job['cfg']} gpu{job['gpu']} pid={job['proc'].pid}")
            else:
                rotated = run_dir / f"stdout.attempt{job['attempt']}.log"
                if stdout_log.exists():
                    stdout_log.replace(rotated)
                entry["attempts"] = job["attempt"]
                entry["status"] = "retry" if job["attempt"] < MAX_ATTEMPTS else "failed"
                tail = ""
                if rotated.exists():
                    tail = "\n".join(rotated.read_text(errors="replace")
                                     .splitlines()[-20:])
                record["stdout_tail"] = tail
                log(f"FAILED {job['cfg']} gpu{job['gpu']} rc={rc} "
                    f"attempt={job['attempt']} -> {entry['status']}")
            entry["runs"].append(record)
            self._release(job)
        self.running = still

    def _release(self, job):
        fh = job.get("lock_fh")
        if fh is not None:
            try:
                fh.seek(0)
                fh.truncate()
                fh.close()
            except OSError:
                pass
            job["lock_fh"] = None
        lfh = job.get("log_fh")
        if lfh is not None:
            try:
                lfh.close()
            except OSError:
                pass
            job["log_fh"] = None

    def try_dispatch(self, pending):
        now = time.time()
        orphan_gpus = {o["gpu"] for o in self.orphans if o["gpu"] is not None}
        for gpu in CANDIDATE_GPUS:
            if len(self.running) + len(self.orphans) >= MAX_GPUS or not pending:
                break
            if any(j["gpu"] == gpu for j in self.running) or gpu in orphan_gpus:
                continue
            if self.state["gpu_cooldown_until"].get(str(gpu), 0) > now:
                continue
            free, detail = gpu_snapshot(gpu)
            self.state["gpus"][str(gpu)] = {"t": utcnow(), **detail}
            if not free:
                continue
            try:
                fh = acquire_lock(gpu)
            except OSError:
                log(f"gpu{gpu}: project lock contended, skip")
                continue
            if fh is None:
                log(f"gpu{gpu}: live project lock held elsewhere, skip")
                continue
            free2, detail2 = gpu_snapshot(gpu)  # recheck right after lock
            if not free2:
                log(f"gpu{gpu}: became busy between check and lock, release")
                self._release({"lock_fh": fh, "log_fh": None})
                continue
            ok, msg = cuda_probe(gpu)
            self.state["gpus"][str(gpu)]["probe"] = {"ok": ok, "msg": msg, "t": utcnow()}
            if not ok:
                log(f"gpu{gpu}: CUDA probe failed: {msg}; cooldown {GPU_COOLDOWN_S}s")
                self.state["gpu_cooldown_until"][str(gpu)] = now + GPU_COOLDOWN_S
                self._release({"lock_fh": fh, "log_fh": None})
                continue
            cfg = pending.pop(0)
            entry = self.state["configs"][cfg]
            attempt = entry["attempts"] + 1
            run_dir = RUN_DIR / "runs" / cfg
            run_dir.mkdir(parents=True, exist_ok=True)
            log_fh = (run_dir / "stdout.log").open("w")
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu),
                       HF_HUB_OFFLINE="1", KP_RUN_DIR=str(RUN_DIR))
            proc = subprocess.Popen(
                [PY, "-m", "fm_finetune.cli", "train", cfg, "--device", "cuda"],
                cwd=CODE_DIR, env=env, stdout=log_fh, stderr=subprocess.STDOUT,
                start_new_session=True)
            (run_dir / "dispatch.json").write_text(json.dumps({
                "config": cfg, "pid": proc.pid, "gpu": gpu, "attempt": attempt,
                "watcher_pid": os.getpid(), "start": utcnow()}))
            entry["status"] = "running"
            entry["attempts"] = attempt
            self.running.append({"proc": proc, "gpu": gpu, "cfg": cfg,
                                 "attempt": attempt, "lock_fh": fh, "log_fh": log_fh})
            log(f"dispatch {cfg} -> gpu{gpu} pid={proc.pid} attempt={attempt}")

    def run(self):
        log(f"watcher start pid={os.getpid()} interval={INTERVAL_S}s "
            f"max_gpus={MAX_GPUS} contract={os.environ.get('KP_BASE_CONTRACT')} "
            f"candidate_gpus={CANDIDATE_GPUS} share_mode={SHARE_MODE} "
            f"share_mem_free_mib={SHARE_MEM_FREE_MIB if SHARE_MODE else '-'} "
            f"orphans_adopted={len(self.orphans)}")
        while True:
            self.check_orphans()
            self.reap()
            gate = self.manifest_gate()
            if gate != self._last_gate:
                log(f"manifest gate: {gate or 'ok (verified common manifest present)'}")
                self._last_gate = gate
            pending = self.queue()
            stop = STOP_PATH.exists()
            if stop:
                log("STOP file present: no new dispatches")
            elif gate is not None:
                pass  # gate reason already logged on change; nothing dispatches
            else:
                self.try_dispatch(list(pending))
            self.state["last_check"] = utcnow()
            self.state["manifest_gate"] = gate or "ok"
            self.state["running"] = [{"cfg": j["cfg"], "gpu": j["gpu"],
                                      "pid": j["proc"].pid, "attempt": j["attempt"]}
                                     for j in self.running]
            self.state["orphans"] = list(self.orphans)
            pending_after = self.queue()
            write_state(self.state)
            if not self.running and not self.orphans and (
                    stop or (gate is None and not pending_after)):
                done = sum(1 for e in self.state["configs"].values()
                           if e["status"] == "done")
                failed = [c for c, e in self.state["configs"].items()
                          if e["status"] == "failed"]
                blocked = [c for c in POWER_CONFIGS
                           if self.state["configs"][c]["status"] != "done"
                           and not (CONTRACT_MARKER.exists()
                                    and os.environ.get("KP_BASE_CONTRACT"))]
                log(f"watcher exit: done={done} failed={failed} "
                    f"contract_blocked={blocked if blocked else '[]'} "
                    f"manifest_gate={gate} stop={stop}")
                self.state["exited"] = utcnow()
                write_state(self.state)
                return 0 if not failed else 4
            time.sleep(INTERVAL_S)


def main():
    WATCH_DIR.mkdir(parents=True, exist_ok=True)
    fh = PID_PATH.open("a+")
    try:
        fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        print("another gpu_watch instance is already running; refusing to start",
              file=sys.stderr)
        sys.exit(2)
    fh.seek(0)
    fh.truncate()
    fh.write(str(os.getpid()))
    fh.flush()
    sys.exit(Watcher().run())


if __name__ == "__main__":
    main()

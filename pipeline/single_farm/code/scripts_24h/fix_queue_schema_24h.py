"""Fix 24h queue schema (2026-12-01): timesfm3 train/adapter-eval cells were
missing the "arm" field -> dispatch.cell_id KeyError crashed both workers
before any state was written (verified: no state_w*.json, zero cells
processed, nothing to preserve). Adds arm=attn_qkvo (the only 24h arm),
then CPU-prechecks EVERY cell: cell_id computes, no duplicate ids, cell_cmd
constructs. Resets the two failed monitor slots (root cause fixed; not a
blind retry - the crash loop cause is removed and recorded).
"""
import json
import os
import sys
from pathlib import Path

RUN24 = Path(os.environ.get("KP_COLD_RUN_ROOT",
    "/data2/zian/kp_runs/coldstart-24h-20261201"))
CODE = os.environ.get("KP_CODE_DIR",
    str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, CODE)

fixed = 0
for name in ("queue_w1.json", "queue_w2.json", "queue_master.json"):
    p = RUN24 / name
    q = json.loads(p.read_text())
    for c in q:
        if c.get("base") == "timesfm3" and c["kind"] in ("train", "eval") \
                and (c["kind"] == "train" or c.get("adapter")) \
                and "arm" not in c:
            c["arm"] = "attn_qkvo"
            fixed += 1
    p.write_text(json.dumps(q, indent=1))
print(f"arm field added to {fixed} cells")

from coldstart.dispatch import cell_cmd, cell_id  # noqa: E402

report = {"cells": 0, "duplicate_ids": [], "errors": []}
seen = {}
for name in ("queue_w1.json", "queue_w2.json"):
    for c in json.loads((RUN24 / name).read_text()):
        report["cells"] += 1
        try:
            cid = cell_id(c)
            cmd = cell_cmd(c)
            if cid in seen:
                report["duplicate_ids"].append([cid, seen[cid], name])
            seen[cid] = name
        except Exception as e:  # noqa
            report["errors"].append({"cell": c, "error": str(e)})
report["unique_ids"] = len(seen)
report["pass"] = not report["duplicate_ids"] and not report["errors"]
(RUN24 / "logs" / "queue_precheck.json").write_text(
    json.dumps(report, indent=1, default=str))
print(json.dumps({k: v for k, v in report.items() if k != "errors"},
                 indent=1))
assert report["pass"], report["errors"][:3]

# reset ONLY our failed slots (root cause fixed)
ms = json.loads((RUN24 / "monitor_state.json").read_text())
for slot in ("w1", "w2"):
    info = ms["slots"].get(slot, {})
    if info.get("status") == "failed":
        ms["slots"][slot] = {
            "status": "finished", "restarts": 0,
            "reset_reason": "cell_id KeyError 'arm' (queue schema) fixed; "
                            "precheck pass logs/queue_precheck.json; workers "
                            "had crashed pre-state, zero cells processed"}
(RUN24 / "monitor_state.json").write_text(json.dumps(ms, indent=1))
print("slots reset:", {s: ms["slots"][s]["status"] for s in ("w1", "w2")})

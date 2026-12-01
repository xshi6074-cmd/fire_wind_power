"""Release each family after real first-piece updates, reload and scoring.

Uses canonical dispatcher paths and the receiver's report population.
This reads evidence; it never launches a model or a GPU.
"""
import json
import math
import os
import sys
from pathlib import Path

CODE = Path(os.environ.get("KP_CODE_DIR", Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(CODE))
from coldstart import dispatch

RUN24 = Path(os.environ.get("KP_COLD_RUN_ROOT", dispatch.RUN_ROOT))


def group_key(cell):
    return cell.get("wind_arm") or "none", cell.get("cleaning") or "original"


def release():
    paths = [RUN24 / f"queue_{name}.json" for name in ("w1", "w2")]
    queues = {p: json.loads(p.read_text()) for p in paths if p.exists()}
    cells = [c for queue in queues.values() for c in queue]
    groups = {group_key(c) for c in cells
              if "awaiting first-piece gate" in c.get("blocked_reason", "")}
    readiness = {}
    for key in sorted(groups):
        first = [c for c in cells if group_key(c) == key
                 and c.get("kind") in ("train", "eval")
                 and c.get("base") in ("chronos2", "timesfm3")
                 and str(c.get("D")) in ("7", "14") and c.get("H") == 144]
        checks = []
        for cell in first:
            ok, detail = dispatch.gate(cell)
            if ok and cell["kind"] == "train":
                data = json.loads((dispatch.train_run_dir(cell) / "summary.json").read_text())
                diff = data.get("update_reload_evidence", {}).get("reload_max_abs_diff")
                ok = isinstance(diff, (int, float)) and math.isfinite(diff) and diff <= 1e-4
                if not ok:
                    detail = "missing, non-finite or excessive reload difference"
            checks.append({"cell_id": dispatch.cell_id(cell), "ok": bool(ok), "detail": detail})
        readiness[key] = {"ok": len(first) == 8 and all(c["ok"] for c in checks),
                          "expected_first_pieces": 8, "found": len(first), "checks": checks}
    released = 0
    for path, queue in queues.items():
        changed = False
        for cell in queue:
            if "awaiting first-piece gate" in cell.get("blocked_reason", "") \
                    and readiness.get(group_key(cell), {}).get("ok"):
                del cell["blocked_reason"]
                changed = True
                released += 1
        if changed:
            temporary = path.with_suffix(".release.tmp")
            temporary.write_text(json.dumps(queue, indent=1))
            temporary.replace(path)
    out = {"all_first_piece_ok": all(v["ok"] for v in readiness.values()),
           "released_cells": released,
           "groups": {"/".join(k): v for k, v in readiness.items()}}
    (RUN24 / "logs").mkdir(parents=True, exist_ok=True)
    temporary = RUN24 / "logs/arm_gate_release.tmp"
    temporary.write_text(json.dumps(out, indent=1))
    temporary.replace(RUN24 / "logs/arm_gate_release.json")
    return out


if __name__ == "__main__":
    result = release()
    print(json.dumps({"all_ok": result["all_first_piece_ok"],
                      "released": result["released_cells"]}))

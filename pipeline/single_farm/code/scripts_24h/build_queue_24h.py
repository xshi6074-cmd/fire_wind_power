"""Build the 24h-extension queue shards (2026-12-01) and the resource
monitor. Queue: ready cells only (wind residual + QKVO mainline, H=144,
FULL + D7/14/30/90, three bases frozen/QKVO). Power (farm-total) and the
October cold-24h comparison stay in queue_master as blocked-pending-
implementation entries - not sharded, not faked ready.
"""
import json
from pathlib import Path

import os
RUN24 = Path(os.environ.get(
    "KP_COLD_RUN_ROOT",
    "/data2/zian/kp_runs/coldstart-24h-20261201"))
BASES = ["timesfm25", "chronos2", "timesfm3"]
SEGS = ["7", "14", "30", "90", "FULL"]  # manifest dirs D{D}_H144
H = 144

cells = []
# first pieces first: D7 trains for all bases, then their evals, frozen evals
for seg in SEGS:
    for base in BASES:
        tr = {"kind": "train", "base": base, "D": seg, "H": H}
        ev = {"kind": "eval", "base": base, "D": seg, "H": H,
              "adapter": True}
        if base == "timesfm3":
            tr["arm"] = "attn_qkvo"
            ev["arm"] = "attn_qkvo"
        cells.append(tr)
        cells.append(ev)
for base in BASES:
    cells.append({"kind": "eval", "base": base, "D": "7", "H": H})  # frozen

# order: interleave so each worker gets a mix; D7 first
def order(c):
    seg_rank = {s: i for i, s in enumerate(SEGS)}
    kind_rank = {"train": 0, "eval": 1}
    return (seg_rank[str(c["D"])], kind_rank[c["kind"]], c["base"],
            bool(c.get("adapter")))

cells.sort(key=order)
w1 = cells[0::2]
w2 = cells[1::2]

master = cells + [
    {"kind": "powerB", "base": b, "D": seg, "H": H,
     "blocked_reason": "farm-total power 24h: powerB full-segment/D-fit "
                       "generalization pending CPU implementation"}
    for b in ("timesfm25", "chronos2", "timesfm3") for seg in SEGS]
master += [
    {"kind": "train", "base": "october_sp", "D": seg, "H": H,
     "blocked_reason": "October cold-24h comparison: H144 tensors/stats "
                       "prep pending (CPU); simplified GRU is NOT trained"}
    for seg in SEGS]

import sys as _sys
for _n in ("queue_w1.json", "queue_w2.json"):
    _p = RUN24 / _n
    if _p.exists() and len(json.loads(_p.read_text())) > len(cells) // 2             and "--force" not in _sys.argv:
        _sys.exit(f"refusing to overwrite non-empty {_n} "
                  f"({len(json.loads(_p.read_text()))} cells); pass --force "
                  "to rebuild from scratch")
(RUN24 / "queue_master.json").write_text(json.dumps(master, indent=1))
(RUN24 / "queue_w1.json").write_text(json.dumps(w1, indent=1))
(RUN24 / "queue_w2.json").write_text(json.dumps(w2, indent=1))
shards = {"w1": len(w1), "w2": len(w2), "master": len(master),
          "ready_sharded": len(cells),
          "blocked_pending_implementation": len(master) - len(cells),
          "rule": "shards disjoint, union == ready cells; blocked cells "
                  "stay in master only until implemented"}
(RUN24 / "queue_shards.json").write_text(json.dumps(shards, indent=1))
print(json.dumps(shards, indent=1))

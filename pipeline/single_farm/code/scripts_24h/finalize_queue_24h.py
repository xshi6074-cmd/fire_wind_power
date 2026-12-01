"""Queue finalization for the 24h extension (2026-12-01): append the 15
farm-total power cells and 4 October cold-24h cells (D7-90; FULL October
24h is REUSED from october-supplement-fix1, not retrained) to the worker
shards; master keeps a reuse note instead of the old blocked entries.
Idempotent; shards stay disjoint.
"""
import json
from pathlib import Path

import os
RUN24 = Path(os.environ.get(
    "KP_COLD_RUN_ROOT",
    "/data2/zian/kp_runs/coldstart-24h-20261201"))
H = 144
SEGS = ["7", "14", "30", "90", "FULL"]

new_cells = []
for seg in SEGS:
    for b in ("timesfm25", "chronos2", "timesfm3"):
        new_cells.append({"kind": "powerB", "base": b, "D": seg, "H": H})
for seg in ("7", "14", "30", "90"):
    new_cells.append({"kind": "train", "base": "october_sp", "D": seg, "H": H})
    new_cells.append({"kind": "eval", "base": "october_sp", "D": seg, "H": H})

w1 = json.loads((RUN24 / "queue_w1.json").read_text())
w2 = json.loads((RUN24 / "queue_w2.json").read_text())
existing = {json.dumps(c, sort_keys=True) for c in w1 + w2}
add = [c for c in new_cells if json.dumps(c, sort_keys=True) not in existing]
for i, c in enumerate(add):
    (w1 if i % 2 == 0 else w2).append(c)
(RUN24 / "queue_w1.json").write_text(json.dumps(w1, indent=1))
(RUN24 / "queue_w2.json").write_text(json.dumps(w2, indent=1))

master = w1 + w2 + [{
    "kind": "reuse", "base": "october_sp", "D": "FULL", "H": H,
    "note": "FULL-segment October 24h reused from october-supplement-fix1 "
            "(epoch budget, published); simplified GRU is NOT trained"}]
(RUN24 / "queue_master.json").write_text(json.dumps(master, indent=1))
shards = {"w1": len(w1), "w2": len(w2), "master": len(master),
          "appended_now": len(add),
          "power_cells": 15, "october_cells": 8,
          "october_full": "reused (not a training cell)"}
(RUN24 / "queue_shards.json").write_text(json.dumps(shards, indent=1))
print(json.dumps(shards, indent=1))

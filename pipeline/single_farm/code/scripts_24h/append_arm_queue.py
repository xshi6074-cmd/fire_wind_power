"""Append the two ablation arms to the 24h queue (2026-12-01).

Arms (independent, common control = current mainline):
- wind_arm=wake  ("NWP+wake-corrected baseline"): only the per-turbine wind
  residual baseline changes;
- wind_arm=clean ("data cleaning"): only causal hard-rule label masks change.
Chronos2/TimesFM3 QKVO, D7/14/30/90 x H6/24/144. First-piece cells (D7 and
D14, both models, both arms, H144) are UNBLOCKED so the GPU gate chain runs
first when a card frees; all remaining arm cells are blocked_reason
"awaiting first-piece gate" until the gate script verifies the 4
first-piece trains (update/reload evidence) + evals. Cleaning-arm direct
power cells stay blocked pending the powerB clean variant implementation.
Idempotent; arm cells carry wind_arm -> distinct cell_ids.
"""
import json
from pathlib import Path

import os
RUN24 = Path(os.environ.get(
    "KP_COLD_RUN_ROOT",
    "/data2/zian/kp_runs/coldstart-24h-20261201"))
MODELS = ["chronos2", "timesfm3"]
DS = ["7", "14", "30", "90"]
HS = [6, 24, 144]
ARMS = ["wake", "clean"]
GATE = ("awaiting first-piece gate: D7+D14 x chronos2+timesfm3 x arm H144 "
        "train(reload evidence)+eval must pass on a free card first")

first_piece, rest = [], []
for arm in ARMS:
    for D in DS:
        for H in HS:
            for base in MODELS:
                tr = {"kind": "train", "base": base, "D": D, "H": H,
                      "arm": "attn_qkvo", "wind_arm": arm}
                ev = {"kind": "eval", "base": base, "D": D, "H": H,
                      "arm": "attn_qkvo", "adapter": True, "wind_arm": arm}
                if D in ("7", "14") and H == 144:
                    first_piece += [tr, ev]
                else:
                    tr["blocked_reason"] = GATE
                    ev["blocked_reason"] = GATE
                    rest += [tr, ev]
power_clean = [{"kind": "powerB", "base": b, "D": D, "H": H,
                "blocked_reason": "cleaning-arm direct power residual: "
                                  "powerB clean variant pending "
                                  "implementation (cleaned D-fit mapping + "
                                  "power-invalid label masks)"}
               for b in MODELS for D in DS for H in HS]

w1 = json.loads((RUN24 / "queue_w1.json").read_text())
w2 = json.loads((RUN24 / "queue_w2.json").read_text())
existing = {json.dumps(c, sort_keys=True) for c in w1 + w2}
add = [c for c in first_piece + rest + power_clean
       if json.dumps(c, sort_keys=True) not in existing]
for i, c in enumerate(add):
    (w1 if i % 2 == 0 else w2).append(c)
(RUN24 / "queue_w1.json").write_text(json.dumps(w1, indent=1))
(RUN24 / "queue_w2.json").write_text(json.dumps(w2, indent=1))
shards = json.loads((RUN24 / "queue_shards.json").read_text())
shards.update({"w1": len(w1), "w2": len(w2),
               "arm_first_piece_unblocked": len(first_piece),
               "arm_blocked_awaiting_gate": len(rest),
               "arm_power_clean_blocked": len(power_clean)})
(RUN24 / "queue_shards.json").write_text(json.dumps(shards, indent=1))
print(json.dumps(shards, indent=1))

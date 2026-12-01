"""October-structure cold-24h preparation (CPU, 2026-12-01).

Builds per-D H144 tensors + stats for the REAL October structure
(WindNetSP 本站/邻机 GRU+MLP) via the authoritative oct_cold builders.
The simplified GRU is NOT trained. FULL-segment October 24h already exists
(october-supplement-fix1, epoch budget) and is REUSED, not retrained.
Run with KP_COLD_RUN_ROOT=/data2/zian/kp_runs/coldstart-24h-20261201.
"""
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("KP_COLD_RUN_ROOT",
                      "/data2/zian/kp_runs/coldstart-24h-20261201")
CODE = Path(os.environ.get("KP_CODE_DIR",
    Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(CODE))
from coldstart.oct_cold import build_d_tensors  # noqa: E402
from october_supplement.dataset import compute_stats  # noqa: E402

RUN24 = Path(os.environ["KP_COLD_RUN_ROOT"])
report = {}
for D in (7, 14, 30, 90):
    cell = f"D{D}_H144"
    d = RUN24 / "manifests" / cell
    npz = d / "october_train.npz"
    if not npz.exists():
        print(f"{cell}: building tensors ...", flush=True)
        build_d_tensors(D, 144)
    stats = d / "stats.json"
    if not stats.exists():
        print(f"{cell}: fitting stats (own train tensors only) ...", flush=True)
        compute_stats(npz, stats)
    report[cell] = {"tensors": npz.exists(), "stats": stats.exists()}
    print(json.dumps({cell: report[cell]}), flush=True)

report["FULL"] = {"reused": "october-supplement-fix1 24h results "
                           "(epoch budget) - not retrained"}
(RUN24 / "manifests" / "october_h144_prep.json").write_text(
    json.dumps(report, indent=1))
print(json.dumps(report, indent=1), flush=True)

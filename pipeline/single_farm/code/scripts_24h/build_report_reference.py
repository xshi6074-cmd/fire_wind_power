"""build_report_reference.py - generate the common-origin manifest and the
float64 label/mask reference for a NEW dataset (2026-12-01).

Replaces the old dependency on KP_RUN_DIR/full_eval/points/
frozen__W_DIRECT__chronos2.parquet (a by-product of our old Chronos run).
Truth here is generated DIRECTLY from SCADA - no model predictions are used
as labels. Outputs under $KP_RUN_DIR:
  manifest/common_origins.parquet   (split, block, farm, turbine, origin,
                                     usable) - block W_NWP_ERROR; the
                                     loader intersects usable across the
                                     blocks present, so this defines the
                                     common key set of the new dataset
  labels/report_reference.parquet   (farm, turbine, origin, lead_idx,
                                     label float64 = observed wind speed,
                                     mask bool = wind validity) for the
                                     val origins x 144 leads
Consumers accept KP_LABEL_REF=<path to report_reference.parquet>
(default: the historical KP_RUN_DIR parquet, unchanged for our old runs).

Report origins: hourly grid over cfg val_origins with the same 25h tail
rule as fm_finetune.data.origin_grid; a window is usable when the
W_NWP_ERROR maker builds it (72h history + NWP availability + 144 labels).
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

CODE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(CODE_DIR))
from fm_finetune import configs as C  # noqa: E402
from fm_finetune.data import STATIC, WindowMaker, origin_grid  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-dir", default=os.environ.get("KP_RUN_DIR"))
    ap.add_argument("--blocks", default="W_NWP_ERROR",
                    help="comma list; keys = intersection of usable across "
                         "these blocks")
    args = ap.parse_args()
    if not args.run_dir:
        sys.exit("set --run-dir or KP_RUN_DIR")
    run_dir = Path(args.run_dir)
    (run_dir / "manifest").mkdir(parents=True, exist_ok=True)
    (run_dir / "labels").mkdir(parents=True, exist_ok=True)
    blocks = args.blocks.split(",")
    makers = {b: WindowMaker(b, C.SHARED["history_points"],
                             C.SHARED["future_points"]) for b in blocks}
    origins = origin_grid("val", C.SHARED)
    rows, ref_rows = [], []
    n_usable = 0
    missing_turbines = set()
    for split in ("val",):
        for farm in STATIC:
            for turbine in STATIC[farm]["turbines"]:
                for origin in origins:
                    usable_all = True
                    rec_main = None
                    for b, mk in makers.items():
                        try:
                            rec, _ = mk.make_window(farm, turbine, origin)
                        except FileNotFoundError:
                            missing_turbines.add(turbine)
                            rec = None
                        if rec is None:
                            usable_all = False
                            break
                        if b == "W_NWP_ERROR":
                            rec_main = rec
                    rows.append({"split": split, "block": blocks[0],
                                 "farm": farm, "turbine": turbine,
                                 "origin": origin, "usable": usable_all})
                    if usable_all and rec_main is not None:
                        n_usable += 1
                        for j in range(144):
                            ref_rows.append({
                                "farm": farm, "turbine": turbine,
                                "origin": origin, "lead_idx": j,
                                "label": float(rec_main["label"][j])
                                if np.isfinite(rec_main["label"][j])
                                else np.nan,
                                "mask": bool(rec_main["label_mask"][j])})
    man = pd.DataFrame(rows)
    man.to_parquet(run_dir / "manifest" / "common_origins.parquet",
                   index=False)
    ref = pd.DataFrame(ref_rows)
    ref.to_parquet(run_dir / "labels" / "report_reference.parquet",
                   index=False)
    import hashlib
    meta = {"missing_turbines": sorted(missing_turbines),
        "sha256": hashlib.sha256(
        (run_dir / "labels" / "report_reference.parquet").read_bytes()
    ).hexdigest(),
        "n_origins_grid": int(len(origins)),
            "n_usable_windows": n_usable,
            "n_reference_rows": int(len(ref)),
            "label": "observed wind speed (float64), from SCADA directly; "
                     "no model predictions involved",
            "mask": "wind validity of the mainline W_NWP_ERROR window",
            "note": "set KP_LABEL_REF to this parquet for eval; the "
                    "historical default (old Chronos points file) is NOT "
                    "required on a new dataset"}
    (run_dir / "labels" / "reference_meta.json").write_text(
        json.dumps(meta, indent=1))
    print(json.dumps(meta, indent=1))


if __name__ == "__main__":
    main()

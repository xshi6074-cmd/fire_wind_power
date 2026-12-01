"""H2 (20min) comparison: re-score existing H6 report-set points at lead<2.

No new training/inference: the first two lead points of every H6 eval are
exactly the H2 task. Writes score_h2.json next to each points_val.parquet
(separate file; formal H6 score_val.json and gates are untouched). Only
cells whose H6 eval exists are scored; missing cells are listed as pending.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

CODE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(CODE_DIR))
from fm_finetune import configs as C  # noqa: E402
from fm_finetune.evaluate import score  # noqa: E402

RUN_ROOT = Path("/data2/zian/kp_runs/coldstart-grid-20261129")
FM_RUN_DIR = Path("/data2/zian/kp_runs/fm-finetune-20261126-share3")
FM_POINTS = FM_RUN_DIR / "full_eval/points/frozen__W_DIRECT__chronos2.parquet"
KEYS4 = ["farm", "turbine", "origin", "lead_idx"]
BLOCK = "W_NWP_ERROR"
H2 = 2


def rescore(points_path, cfg_id, D, ref):
    df = pd.read_parquet(points_path)
    df = df[df["lead_idx"] < H2]
    df["origin"] = pd.to_datetime(df["origin"]).dt.tz_convert("UTC")
    m = df.merge(ref, on=KEYS4, validate="one_to_one")
    if len(m) != len(df):
        raise RuntimeError(f"{cfg_id}: key mismatch {len(m)} vs {len(df)}")
    scored = m[KEYS4 + ["pred"]].copy()
    scored["label"] = m["label_ref"]
    scored["mask"] = m["mask_ref"]
    sc = score(scored, 0, int(df[["farm", "turbine", "origin"]]
                               .drop_duplicates().shape[0]), BLOCK)
    sc["config"] = cfg_id
    sc["D"] = D
    sc["H_points"] = H2
    sc["derived_from"] = str(points_path)
    sc["note"] = ("H2 (20min) re-scored from the H6 eval points (lead<2); "
                  "identical origins/labels/mask; no new training")
    out = points_path.parent / "score_h2.json"
    out.write_text(json.dumps(sc, indent=1, default=str))
    return {"config": cfg_id,
            "kelmarsh_rmse": sc["farms"]["Kelmarsh"]["overall"]["rmse"],
            "penmanshiel_rmse": sc["farms"]["Penmanshiel"]["overall"]["rmse"]}


def main():
    ref = pd.read_parquet(FM_POINTS, columns=KEYS4 + ["label", "mask"])
    ref = ref[ref["lead_idx"] < H2]
    ref["origin"] = pd.to_datetime(ref["origin"]).dt.tz_convert("UTC")
    ref = ref.rename(columns={"label": "label_ref", "mask": "mask_ref"})
    done, pending = [], []
    for pts in sorted(RUN_ROOT.glob("eval/*/points_val.parquet")):
        cfg_dir = pts.parent.name
        if "__smoke" in cfg_dir or cfg_dir.startswith(("powerA", "powerB",
                                                       "exp1")):
            continue
        # H6 wind cells only (H24 cells do not contain the H2 task boundary
        # semantics of the 1h comparison... they do contain lead<2 as well,
        # but the recursive comparison is defined on the H1 cells)
        if not cfg_dir.endswith("_H6") and "_H6__" not in cfg_dir:
            continue
        parts = cfg_dir.split("__")
        D = next((int(p[1:]) for p in parts if p.startswith("D")
                  and p[1:].isdigit()), None)
        try:
            done.append(rescore(pts, cfg_dir, D, ref))
        except Exception as e:  # report, don't abort the sweep
            pending.append({"config": cfg_dir, "error": str(e)})
    out = {"H2_points": H2, "scored": done, "failed": pending}
    (RUN_ROOT / "eval" / "h2_rescore_summary.json").write_text(
        json.dumps(out, indent=1, default=str))
    print(json.dumps({"scored": len(done), "failed": len(pending),
                      "results": done}, indent=1))


if __name__ == "__main__":
    main()

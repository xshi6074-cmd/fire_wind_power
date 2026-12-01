"""score_paired.py - common-key paired scoring (2026-12-01).

One command to score a physical arm against its no-physics control on
IDENTICAL keys, truth and mask:
  python score_paired.py --run-root DIR --model chronos2 --D 7 --H 144 \
      --physics wake [--cleaning original]

Reads the two arms' eval points_val.parquet (wind, restored scale) and the
REGISTERED label reference ($KP_RUN_DIR/labels/report_reference.parquet,
hash recorded at build time); asserts:
  - both arms' points exist;
  - the reference hash matches labels/reference_meta.json registration;
  - key sets are intersected (report keys/mask identical by construction -
    cleaning never changes the report population; verified upstream by
    arm-check stage separation);
outputs wind RMSE (m/s, per farm, turbine-then-farm-equal-weight via
fm_finetune.evaluate.score) for both arms + delta, on the common keys.
Farm-total power pairing uses coldstart.power_route outputs (routeA/B
score_val.json) with the common-key machinery (power_common_keys.py).
"""
import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

CODE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(CODE_DIR))
from fm_finetune import configs as C  # noqa: E402
from fm_finetune.evaluate import score  # noqa: E402

KEYS = ["farm", "turbine", "origin", "lead_idx"]
BUDGET = "ep30p5min3cap30000"


def points_path(R, model, D, H, physics, cleaning):
    wa = "" if physics == "none" else f"__arm-{physics}"
    cl = "" if cleaning == "original" else f"__cl-{cleaning}"
    return R / "eval" / (f"W_NWP_ERROR__{model}__attn_qkvo__D{D}_H{H}"
                         f"__{BUDGET}{wa}{cl}") / "points_val.parquet"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-root", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--D", required=True)
    ap.add_argument("--H", type=int, required=True)
    ap.add_argument("--physics", default="wake")
    ap.add_argument("--cleaning", default="original",
                    choices=["teammate", "original", "causal"])
    args = ap.parse_args()
    R = Path(args.run_root)
    run_dir = Path(os.environ.get("KP_RUN_DIR", ""))
    ref_p = Path(os.environ.get("KP_LABEL_REF",
                                run_dir / "labels"
                                / "report_reference.parquet"))
    meta_p = ref_p.parent / "reference_meta.json"
    ref_hash = hashlib.sha256(ref_p.read_bytes()).hexdigest()
    if meta_p.exists():
        reg = json.loads(meta_p.read_text()).get("sha256")
        assert reg in (None, ref_hash), \
            f"reference hash mismatch vs registration: {ref_hash} != {reg}"
    ref = pd.read_parquet(ref_p)
    ref["origin"] = pd.to_datetime(ref["origin"]).dt.tz_convert("UTC")
    ref = ref.rename(columns={"label": "label_ref", "mask": "mask_ref"})

    out = {"model": args.model, "D": args.D, "H": args.H,
           "physics": args.physics, "cleaning": args.cleaning,
           "reference": str(ref_p), "reference_sha256": ref_hash,
           "arms": {}}
    common = None
    dfs = {}
    for phys in ("none", args.physics):
        p = points_path(R, args.model, args.D, args.H, phys, args.cleaning)
        assert p.exists(), f"missing arm points: {p} (run its eval first)"
        df = pd.read_parquet(p)
        df["origin"] = pd.to_datetime(df["origin"]).dt.tz_convert("UTC")
        dfs[phys] = df
        ks = set(map(tuple, df[KEYS].itertuples(index=False)))
        common = ks if common is None else (common & ks)
    for phys, df in dfs.items():
        m = df.merge(ref, on=KEYS, validate="one_to_one")
        m = m[m[KEYS].apply(tuple, axis=1).isin(common)]
        scored = m[KEYS + ["pred"]].copy()
        scored["label"] = m["label_ref"]
        scored["mask"] = m["mask_ref"]
        sc = score(scored, 0, int(df[["farm", "turbine", "origin"]]
                                   .drop_duplicates().shape[0]),
                   "W_NWP_ERROR")
        out["arms"][phys] = {
            f: sc["farms"][f]["overall"]["rmse"] for f in sc["farms"]}
        out["arms"][phys]["n_common_rows"] = int(len(m))
    if args.physics in out["arms"] and "none" in out["arms"]:
        farms = [f for f in ("Kelmarsh", "Penmanshiel")
                 if f in out["arms"][args.physics]
                 and f in out["arms"]["none"]]
        out["delta_physics_minus_control"] = {
            f: out["arms"][args.physics][f] - out["arms"]["none"][f]
            for f in farms}
        out["farms_scored"] = farms
    # derived-power pairing: routeA outputs of both arms on the same truth
    pw = {}
    for phys in ("none", args.physics):
        wa = "" if phys == "none" else f"__arm-{phys}"
        cl = "" if args.cleaning == "original" else f"__cl-{args.cleaning}"
        pp = R / "eval" / (f"powerA__{args.model}_lora__D{args.D}_H{args.H}"
                           f"{wa}{cl}") / "score_val.json"
        if pp.exists():
            sc = json.loads(pp.read_text())
            pw[phys] = {f: {"rmse_kw": sc["farms"][f]["rmse"],
                            "n_points": sc["farms"][f]["n_points"]}
                        for f in sc["farms"]}
    if len(pw) == 2:
        common_farms = [f for f in pw["none"]
                        if f in pw[args.physics]
                        and pw["none"][f]["n_points"]
                        == pw[args.physics][f]["n_points"]]
        out["power_farm_total"] = {
            "arms": pw, "comparable_farms": common_farms,
            "delta_kw": {f: pw[args.physics][f]["rmse_kw"]
                         - pw["none"][f]["rmse_kw"]
                         for f in common_farms},
            "note": "farm-total RMSE kW; equal n_points asserted per farm "
                    "(same complete-farm truth); unequal -> not compared"}
    else:
        out["power_farm_total"] = "pending: run both arms' powerA cells "                                   "(queued with depends_on their wind evals)"
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()

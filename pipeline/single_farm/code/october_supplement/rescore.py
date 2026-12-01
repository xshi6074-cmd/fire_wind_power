"""Rescore seed predictions against the ORIGINAL FM common labels (float64),
not our cached float32 copies. Verifies the cached labels are exactly the
float32 round-trip of the originals first (no tolerance widening).

Output: RUN_DIR/summary_fix1.json with the label check, per-seed scores,
seed mean/spread and the ensemble listed separately.
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

CODE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(CODE_DIR))
from fm_finetune.evaluate import score  # noqa: E402

RUN_DIR = Path(os.environ.get("KP_OCT_RUN_DIR",
                              "/data2/zian/kp_runs/october-supplement-fix1-20261128"))
FM_POINTS = Path(os.environ.get(
    "KP_FM_W_DIRECT_POINTS",
    "/data2/zian/kp_runs/fm-finetune-20261126-share3/full_eval/points/"
    "frozen__W_DIRECT__chronos2.parquet"))
SEEDS = [42, 43, 44]
KEYS = ["farm", "turbine", "origin", "lead_idx"]


def main():
    ref = pd.read_parquet(FM_POINTS, columns=KEYS + ["label", "mask"])
    ref["origin"] = pd.to_datetime(ref["origin"]).dt.tz_convert("UTC")
    ref = ref.rename(columns={"label": "label_ref", "mask": "mask_ref"})

    per_seed, pred_frames = {}, []
    label_check = {}
    for seed in SEEDS:
        df = pd.read_parquet(RUN_DIR / f"seed{seed}" / "points_val.parquet")
        df["origin"] = pd.to_datetime(df["origin"])
        m = df.merge(ref, on=KEYS, validate="one_to_one")
        if len(m) != len(df):
            raise RuntimeError(f"seed{seed}: key mismatch {len(m)} vs {len(df)}")
        ours = m["label"].to_numpy(dtype=np.float64)
        roundtrip = m["label_ref"].to_numpy(dtype=np.float32).astype(np.float64)
        both = np.isfinite(ours) & np.isfinite(roundtrip)
        label_check[seed] = {
            "n": int(len(m)),
            "nan_agree": bool((np.isnan(ours) == np.isnan(roundtrip)).all()),
            "exact_f32_roundtrip": bool((ours[both] == roundtrip[both]).all()),
            "max_abs_diff_vs_f64": float(np.nanmax(np.abs(
                ours - m["label_ref"].to_numpy(dtype=np.float64)))),
            "mask_agree": bool((m["mask"].to_numpy() == m["mask_ref"].to_numpy()).all()),
        }
        scored = m[KEYS + ["pred"]].copy()
        scored["label"] = m["label_ref"]
        scored["mask"] = m["mask_ref"]
        per_seed[seed] = score(scored, 0, len(m) // 144, "W_DIRECT")
        pred_frames.append(m[KEYS + ["pred"]].rename(columns={"pred": f"pred_{seed}"}))

    ens = pred_frames[0]
    for f in pred_frames[1:]:
        ens = ens.merge(f, on=KEYS, validate="one_to_one")
    ens["pred"] = ens[[f"pred_{s}" for s in SEEDS]].mean(axis=1)
    ens = ens.merge(ref, on=KEYS, validate="one_to_one")
    ens_scored = ens[KEYS + ["pred"]].copy()
    ens_scored["label"] = ens["label_ref"]
    ens_scored["mask"] = ens["mask_ref"]
    ens_score = score(ens_scored, 0, len(ens) // 144, "W_DIRECT")
    ens.to_parquet(RUN_DIR / "ensemble_points_val.parquet", index=False)

    farms = ["Kelmarsh", "Penmanshiel"]

    def kp(sc):
        return {f: sc["farms"][f]["overall"]["rmse"] for f in farms}

    rmse = {s: kp(per_seed[s]) for s in SEEDS}
    summary = {
        "labels": "original FM common labels (float64) from " + str(FM_POINTS),
        "label_check": label_check,
        "seeds": {str(s): {"rmse": rmse[s],
                           "mae": {f: per_seed[s]["farms"][f]["overall"]["mae"]
                                   for f in farms},
                           "n_failures": per_seed[s]["n_failures"],
                           "failure_rate": per_seed[s]["failure_rate"]}
                  for s in SEEDS},
        "seed_mean_rmse": {f: float(np.mean([rmse[s][f] for s in SEEDS])) for f in farms},
        "seed_spread_rmse": {f: float(np.std([rmse[s][f] for s in SEEDS])) for f in farms},
        "ensemble_rmse": kp(ens_score),
        "ensemble_mae": {f: ens_score["farms"][f]["overall"]["mae"] for f in farms},
        "scores": {**{str(s): per_seed[s] for s in SEEDS}, "ensemble": ens_score},
    }
    (RUN_DIR / "summary_fix1.json").write_text(json.dumps(summary, indent=1, default=str))
    print(json.dumps({"label_check": label_check[SEEDS[0]],
                      "seed_mean_rmse": summary["seed_mean_rmse"],
                      "seed_spread_rmse": summary["seed_spread_rmse"],
                      "ensemble_rmse": summary["ensemble_rmse"]}))


if __name__ == "__main__":
    main()

"""Aggregate the three seeds: per-seed scores, ensemble (listed separately),
mean/spread across seeds. Ensemble = pointwise mean of the three seeds'
predictions, scored as its own entry (not mixed into the seed mean).
"""
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

CODE_DIR = Path(__file__).resolve().parent.parent
import sys
sys.path.insert(0, str(CODE_DIR))
from fm_finetune.evaluate import score  # noqa: E402

RUN_DIR = Path(os.environ.get("KP_OCT_RUN_DIR",
                              "/data2/zian/kp_runs/october-supplement-20261128"))
SEEDS = [42, 43, 44]
KEYS = ["farm", "turbine", "origin", "lead_idx"]


def main():
    per_seed, frames = {}, []
    for seed in SEEDS:
        d = RUN_DIR / f"seed{seed}"
        per_seed[seed] = json.loads((d / "score_val.json").read_text())
        df = pd.read_parquet(d / "points_val.parquet")
        frames.append(df[KEYS + ["pred"]].rename(columns={"pred": f"pred_{seed}"}))
    ens = frames[0]
    for f in frames[1:]:
        ens = ens.merge(f, on=KEYS, validate="one_to_one")
    ens["pred"] = ens[[f"pred_{s}" for s in SEEDS]].mean(axis=1)
    labels = pd.read_parquet(RUN_DIR / f"seed{SEEDS[0]}/points_val.parquet",
                             columns=KEYS + ["label", "mask"])
    ens = ens.merge(labels, on=KEYS, validate="one_to_one")
    ens_score = score(ens[KEYS + ["pred", "label", "mask"]],
                      0, len(ens) // 144, "W_DIRECT")
    ens.to_parquet(RUN_DIR / "ensemble_points_val.parquet", index=False)

    def kp(sc):
        return {farm: sc["farms"][farm]["overall"]["rmse"] for farm in sc["farms"]}

    farms = ["Kelmarsh", "Penmanshiel"]
    rmse = {s: kp(per_seed[s]) for s in SEEDS}
    summary = {
        "seeds": {str(s): {"best_epoch": per_seed[s].get("best_epoch"),
                           "rmse": rmse[s],
                           "failure_rate": {f: per_seed[s]["farms"][f].get("failure_rate")
                                            for f in farms}} for s in SEEDS},
        "seed_mean_rmse": {f: float(np.mean([rmse[s][f] for s in SEEDS])) for f in farms},
        "seed_spread_rmse": {f: float(np.std([rmse[s][f] for s in SEEDS])) for f in farms},
        "ensemble_rmse": kp(ens_score),
        "ensemble_failure_rate": {f: ens_score["farms"][f].get("failure_rate") for f in farms},
        "ensemble_score": ens_score,
    }
    out = RUN_DIR / "summary.json"
    out.write_text(json.dumps(summary, indent=1, default=str))
    print(json.dumps({"seed_mean_rmse": summary["seed_mean_rmse"],
                      "seed_spread_rmse": summary["seed_spread_rmse"],
                      "ensemble_rmse": summary["ensemble_rmse"]}))


if __name__ == "__main__":
    main()

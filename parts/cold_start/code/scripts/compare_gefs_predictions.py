"""Validate a declared common cohort, then reuse the repository's scoring code.

This checks keys/labels/ratings; matching actual model input arrays must still
be audited separately. Never silently intersect different prediction files.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

from forecast_contract import validate_comparison, validate_predictions


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("predictions", nargs="+", type=Path)
    ap.add_argument("--period", choices=["val", "test"], required=True)
    ap.add_argument("--out", type=Path, required=True, help="New directory outside tracked results")
    args = ap.parse_args()
    if args.out.exists():
        raise FileExistsError(args.out)
    frames = [pd.read_parquet(p) for p in args.predictions]
    frame = pd.concat(frames, ignore_index=True)
    validate_comparison(frame, args.period)
    audits = {f"{target}/{method}": validate_predictions(g, args.period)
              for (target, method), g in frame.groupby(["target", "method"])}
    root = Path(__file__).resolve().parents[1]
    team = root.parents[1] / "wind_prediction" / "code"
    if not team.exists():
        team = root / "_team" / "parts" / "wind_prediction" / "code"
    sys.path.insert(0, str(team))
    from kp_basefit.common import load_config
    from kp_basefit.score import write_outputs
    args.out.mkdir(parents=True)
    pred_path = args.out / "paired_predictions.parquet"
    frame.to_parquet(pred_path, index=False)
    write_outputs(load_config(str(team / "kp_basefit/config.json")), pred_path, args.out)
    (args.out / "comparison_audit.json").write_text(json.dumps({
        "inputs": [str(p.resolve()) for p in args.predictions],
        "period": args.period, "key_label_rating_checks": "passed",
        "input_array_equivalence": "not checked by this tool", "methods": audits,
        "note": "Use common_mask for paired metrics; report failures separately, not as missing labels.",
    }, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(args.out)


if __name__ == "__main__":
    main()

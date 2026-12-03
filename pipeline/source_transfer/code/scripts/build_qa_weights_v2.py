"""Line-B weights v2: flags + physics curtailment candidates."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.block1.qa import curtailment, tools  # noqa: E402

START = pd.Timestamp("2023-08-02", tz="UTC")
END = pd.Timestamp("2023-09-01", tz="UTC")
OUT = ROOT / "data" / "qa"

rows, report = [], {}
for site in ("kelmarsh", "penmanshiel"):
    df = tools.load_clean(site)
    curve = curtailment.power_curve(df)
    cand = curtailment.candidates(df, curve).candidate.fillna(False)
    w = tools.quality_weights(df)
    w = w.where(~cand, w.clip(upper=0.2))
    d = df[["timestamp_utc", "turbine_id"]].copy()
    d["weight"] = w.to_numpy()
    d = d[(d.timestamp_utc >= START) & (d.timestamp_utc < END)].copy()
    d["site"] = site
    rows.append(d)
    report[site] = {
        "rows": int(len(d)),
        "candidate_rate": float(cand[(df.timestamp_utc >= START) & (df.timestamp_utc < END)].mean()),
        "weight_mean": float(d.weight.mean()),
        "low_weight_share": float((d.weight < 0.8).mean()),
    }

pd.concat(rows, ignore_index=True).to_parquet(OUT / "weights_30d_v2.parquet", index=False)
(OUT / "report_30d_v2.json").write_text(json.dumps(report, indent=1), encoding="utf-8")
print(json.dumps(report, indent=1))

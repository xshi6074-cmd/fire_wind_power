from pathlib import Path
import json
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.block1 import qa  # noqa: E402

START = pd.Timestamp("2023-08-02", tz="UTC")
END = pd.Timestamp("2023-09-01", tz="UTC")
OUT = ROOT / "data" / "qa"
OUT.mkdir(parents=True, exist_ok=True)

rows, report = [], {}
for site in ("kelmarsh", "penmanshiel"):
    df = qa.tools.load_clean(site)
    w = qa.tools.quality_weights(df)
    d = df[["timestamp_utc", "turbine_id"]].copy()
    d["weight"] = w.to_numpy()
    d = d[(d.timestamp_utc >= START) & (d.timestamp_utc < END)].copy()
    d["site"] = site
    rows.append(d)
    report[site] = {
        "rows": int(len(d)),
        "weight_mean": float(d.weight.mean()),
        "weight_below_0_8": float((d.weight < 0.8).mean()),
        "flags": qa.tools.flag_rates(df),
        "coverage": qa.tools.window_coverage(df, START, END),
    }
pd.concat(rows, ignore_index=True).to_parquet(OUT / "weights_30d.parquet", index=False)
(OUT / "report_30d.json").write_text(json.dumps(report, indent=1, default=str), encoding="utf-8")
for k, v in report.items():
    print(k, "rows", v["rows"], "mean_w", round(v["weight_mean"], 3),
          "low_w_share", round(v["weight_below_0_8"], 3),
          "l3_curt", round(v["flags"].get("l3_curtailment", 0), 4))

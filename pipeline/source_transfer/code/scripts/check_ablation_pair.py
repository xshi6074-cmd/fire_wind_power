"""Paired per-window ablation deltas."""

from pathlib import Path

import pandas as pd

R = Path(__file__).resolve().parents[1] / "results" / "block1" / "coldstart_gefs"
d = pd.concat([pd.read_csv(p) for p in sorted(R.glob("metrics_seed*.csv"))], ignore_index=True)
p = d.pivot_table(index=["window", "line"], columns="no_phy", values="rmse", aggfunc="mean").round(1)
p.columns = ["with_phy", "no_phy"]
p["delta_pct"] = (100 * (p.no_phy / p.with_phy - 1)).round(1)
print(p.loc[(slice(None), ["B_source", "C2_finetune", "D_target30d"]), :].to_string())
p.to_csv(R / "paired_ablation.csv")

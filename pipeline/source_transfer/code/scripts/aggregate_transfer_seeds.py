"""Aggregate 3-seed transfer matrix and correlate with physical distances."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

D = Path("data/transfer_era5")
sim = json.loads((Path("data/physical") / "farm_similarity.json").read_text())
alias = {"la haute borne": "lahauteborne"}


def norm(x):
    x = x.strip().lower()
    return alias.get(x, x)


S = {}
for k, v in sim["pairs"].items():
    a, b = [norm(x) for x in k.split("|")]
    S[(a, b)] = v
    S[(b, a)] = v

runs = []
for p in sorted(D.glob("matrix_seed*.json")):
    runs.append((p.stem, json.loads(p.read_text(encoding="utf-8-sig"))))
if not runs:
    raise SystemExit("no matrix_seed*.json")

rows = {}
for name, m in runs:
    for pair, v in m.items():
        rows.setdefault(pair, {})[name] = v["delta_pct"]

out = []
for pair, vals in rows.items():
    a, b = pair.split("->")
    s = S.get((a, b), {})
    gd = s.get("group_distance", {})
    out.append({
        "source": a, "target": b,
        "delta_mean": float(np.mean(list(vals.values()))),
        "delta_std": float(np.std(list(vals.values()), ddof=1)) if len(vals) > 1 else np.nan,
        "n_seeds": len(vals),
        "S": s.get("similarity"),
        "d_climate": gd.get("climate"),
        "d_terrain": gd.get("terrain"),
        "d_farm": gd.get("farm"),
        "d_power": gd.get("power"),
    })
df = pd.DataFrame(out).sort_values("delta_mean", ascending=False)
df.to_csv(D / "metrics_3seed.csv", index=False)
print(df.round(3).to_string(index=False))
for c in ("S", "d_climate", "d_terrain"):
    x = df.dropna(subset=[c])
    r, p = spearmanr(x[c], x.delta_mean)
    print(c, "rho", round(r, 3), "p", round(p, 3), "n", len(x))

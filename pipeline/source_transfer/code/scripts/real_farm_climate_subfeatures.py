"""Test individual climate sub-features against real-farm transfer gains."""

import json
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

D = Path("data/physical")
F = pd.read_csv(D / "farm_features.csv", index_col=0)
FEATS = {
    "ac144": 0.05, "weibull_k": 0.5, "psd_slope": 0.2,
    "seasonal_amp": 0.5, "diurnal_amp": 0.5, "ws_mean": 1.0, "ti": 0.05,
}
ALIAS = {"la haute borne": "La Haute Borne", "sdwpf": "SDWPF"}


def norm(x):
    x = x.strip()
    return ALIAS.get(x.lower(), {"kelmarsh": "Kelmarsh", "penmanshiel": "Penmanshiel",
                                 "lahauteborne": "La Haute Borne"}.get(x.lower(), x))


def load_gains():
    rows = []
    a = pd.read_csv("data/transfer_era5/metrics_3seed.csv")
    for r in a.itertuples():
        rows.append((norm(r.source), norm(r.target), float(r.delta_mean)))
    b = pd.read_csv("data/transfer_era5/metrics_sdwpf_3seed.csv")
    for r in b.itertuples():
        s, t = r.pair.split("->")
        rows.append((norm(s), norm(t), float(r.mean)))
    return pd.DataFrame(rows, columns=["source", "target", "gain"])


def main():
    g = load_gains()
    pairs = pd.DataFrame([(a, b, float(g[((g.source == a) & (g.target == b)) |
                                      ((g.source == b) & (g.target == a))].gain.mean()))
                          for a, b in combinations(F.index, 2)],
                         columns=["a", "b", "gain"])
    rows = []
    for feat, scale in FEATS.items():
        for r in pairs.itertuples():
            d = abs(float(F.loc[r.a, feat]) - float(F.loc[r.b, feat])) / scale
            rows.append((feat, r.a, r.b, d, r.gain))
    rows = pd.DataFrame(rows, columns=["feature", "a", "b", "distance", "gain"])
    rows.to_csv(D / "real_farm_climate_subfeatures.csv", index=False)
    out = {}
    for feat, sub in rows.groupby("feature"):
        rho, p = spearmanr(sub.distance, sub.gain)
        out[feat] = {"rho": float(rho), "p": float(p), "n": int(len(sub))}
        print(f"{feat:14s} rho={rho:+.3f} p={p:.3f} n={len(sub)}")
    (D / "real_farm_climate_subfeatures.json").write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()

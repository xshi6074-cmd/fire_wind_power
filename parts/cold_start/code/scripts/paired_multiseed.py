"""Paired multi-seed comparison: with vs no P_phy vs wake."""

from pathlib import Path

import numpy as np
import pandas as pd

R = Path(__file__).resolve().parents[1] / "results" / "block1" / "coldstart_gefs"


def main() -> None:
    frames = []
    for p in sorted(R.glob("metrics_seed*.csv")):
        d = pd.read_csv(p)
        d["variant"] = ("wake" if "_wake" in p.name else
                        "resid" if "_resid" in p.name else
                        "nophy" if "_nophy" in p.name else "with")
        frames.append(d)
    d = pd.concat(frames, ignore_index=True)
    out = []
    for line in ["B_source", "C2_finetune", "D_target30d"]:
        for a, b in [("with", "nophy"), ("with", "wake")]:
            x = d[(d.line == line) & (d.variant == a)].set_index(["window", "seed"]).rmse
            y = d[(d.line == line) & (d.variant == b)].set_index(["window", "seed"]).rmse
            j = pd.concat([x, y], axis=1, keys=[a, b]).dropna()
            delta = j[b] - j[a]
            out.append({"line": line, "compare": f"{b} - {a}", "n": len(delta),
                        "mean_delta_kw": round(float(delta.mean()), 1),
                        "std_delta_kw": round(float(delta.std()), 1),
                        "pct": round(float(100 * delta.mean() / j[a].mean()), 2)})
    res = pd.DataFrame(out)
    print(res.to_string(index=False))
    res.to_csv(R / "paired_multiseed.csv", index=False)


if __name__ == "__main__":
    main()

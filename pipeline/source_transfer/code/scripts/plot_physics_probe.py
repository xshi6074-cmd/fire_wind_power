"""Plot behavioral probe: model correction vs NWP, direction, temperature, lead."""

from pathlib import Path
import re
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

D = Path("data/physical")


def bin_mid(s):
    nums = [float(x) for x in re.findall(r"-?\d+\.?\d*", str(s))]
    if len(nums) >= 2:
        return (nums[0] + nums[1]) / 2
    return np.nan


fig, axs = plt.subplots(2, 2, figsize=(11, 7))

# ws: use bin midpoints; wd: sector centers; temp/lead: fixed ordered mids
panels = [
    ("ws", "NWP wind speed (m/s)", "Correction vs NWP wind", None),
    ("wd", "wind direction (deg)", "Correction vs direction", lambda v: int(v) * 30 + 15),
    ("temp", "temperature (C)", "Correction vs temperature",
     [-5, 2.5, 7.5, 12.5, 17.5, 25]),
    ("lead", "lead (h)", "Correction vs lead", [0.5, 2.5, 6, 10, 15, 21]),
]
for ax, (key, xlabel, title, xmap) in zip(axs.ravel(), panels):
    d = pd.read_csv(D / f"probe_by_{key}.csv")
    xcol = d.columns[1]
    if xmap is None:
        d["x"] = d[xcol].map(bin_mid)
    elif callable(xmap):
        d["x"] = d[xcol].map(xmap)
    else:
        cats = list(dict.fromkeys(d[xcol].astype(str)))
        mapping = {c: xmap[i] for i, c in enumerate(cats)}
        d["x"] = d[xcol].astype(str).map(mapping)
    d = d.dropna(subset=["x", "corr_mean"])
    for model, color in (("target", "#1f77b4"), ("mix25", "#d62728")):
        g = d[d.model == model].sort_values("x")
        ax.plot(g.x, g.corr_mean, marker="o", ms=3, lw=1.4, color=color, label=model)
    o = d[d.model == "target"].sort_values("x")
    ax.plot(o.x, o.oracle, "k--", lw=1.2, label="oracle (obs - NWP)")
    ax.set_xlabel(xlabel)
    ax.set_ylabel("mean correction (m/s)")
    ax.set_title(title)
    ax.grid(alpha=0.25)
axs[0, 0].legend(fontsize=8)
fig.suptitle("Penmanshiel: what the adapter corrects (prediction - NWP)", fontsize=12)
fig.tight_layout()
fig.savefig(D / "fig_physics_probe.png", dpi=150)

rep = {}
for key in ("ws", "wd", "temp", "lead"):
    d = pd.read_csv(D / f"probe_by_{key}.csv")
    for model in ("target", "mix25"):
        g = d[d.model == model].dropna(subset=["corr_mean", "oracle"])
        rep[f"{key}_{model}"] = float(np.corrcoef(g.corr_mean, g.oracle)[0, 1])
print(rep)
pd.Series(rep).to_csv(D / "probe_corr.csv", header=["corr_with_oracle"])
print("saved")

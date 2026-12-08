"""Figure: farm similarity feature differences and group contributions."""

import ast
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch

OUT = Path("data/physical")
d = pd.read_csv(OUT / "farm_features.csv", index_col=0)
sim = json.loads((OUT / "farm_similarity.json").read_text())
a, b = d.index

scales = {
    "elev_std_m": (20, "terrain"), "elev_range_m": (50, "terrain"),
    "slope_mean_deg": (5, "terrain"), "tri_m": (20, "terrain"),
    "seasonal_amp": (0.5, "climate"), "diurnal_amp": (0.5, "climate"),
    "ac144": (0.05, "climate"), "ti": (0.05, "climate"),
    "psd_slope": (0.2, "climate"), "weibull_k": (0.5, "climate"),
    "ws_mean": (1.0, "climate"), "wake_loss": (0.05, "farm"),
    "spacing_d": (1.0, "farm"), "layout_area_km2": (2.0, "farm"),
    "hub_height_m": (20, "farm"), "rated_mw": (10, "farm"),
    "cf": (0.1, "power"),
}
rows = []
for k, (s, g) in scales.items():
    rows.append((k, abs(float(d.loc[a, k]) - float(d.loc[b, k])) / s, g))
r = pd.DataFrame(rows, columns=["feature", "diff", "group"]).sort_values("diff")
colors = {"terrain": "#8c6d31", "climate": "#1f77b4", "farm": "#d62728", "power": "#2ca02c"}

fig, ax = plt.subplots(1, 2, figsize=(11, 4.2), gridspec_kw={"width_ratios": [2.2, 1]})
labels=[f.replace("_", " ") for f in r.feature]
ax[0].barh(labels, r["diff"], color=[colors[g] for g in r.group])
ax[0].set_xlabel("normalized difference  |K - P| / physical scale")
ax[0].set_title("Feature differences (top drivers on the right)")
ax[0].grid(axis="x", alpha=0.25)
ax[0].legend(handles=[Patch(color=c, label=l) for l, c in colors.items()], fontsize=8, loc="lower right")

g = pd.Series(sim["weighted_contribution"])
ax[1].bar(g.index, g.values, color=[colors[k] for k in g.index])
ax[1].set_ylabel("share of squared distance")
ax[1].set_title(f"Group contribution\nS = {sim['similarity']:.2f}")
ax[1].grid(axis="y", alpha=0.25)
fig.suptitle(f"Physical similarity: {a} vs {b}", fontsize=11)
fig.tight_layout()
fig.savefig(OUT / "fig_farm_similarity.png", dpi=150)

# wind rose comparison
fig = plt.figure(figsize=(4.2, 4.2))
ax = fig.add_subplot(111, projection="polar")
theta = np.deg2rad(np.arange(15, 360, 30))
for name, color in ((a, "#1f77b4"), (b, "#d62728")):
    rose = np.array(ast.literal_eval(d.loc[name, "rose"]), float)
    ax.plot(np.r_[theta, theta[0]], np.r_[rose, rose[0]], color=color, lw=1.4, label=name)
ax.set_theta_zero_location("N")
ax.set_theta_direction(-1)
ax.set_title("Wind rose (12 sectors)")
ax.legend(fontsize=8, loc="lower right")
fig.tight_layout()
fig.savefig(OUT / "fig_wind_rose.png", dpi=150)
print("saved")

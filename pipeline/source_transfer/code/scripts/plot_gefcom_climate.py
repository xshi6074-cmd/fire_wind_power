"""Plot GEFCom climate distance vs zero-shot transfer gain."""

from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

D = Path("data/physical")
r = pd.read_csv(D / "gefcom_climate_transfer.csv")
fig, ax = plt.subplots(figsize=(5.6, 4.2))
sc = ax.scatter(r.d_climate, r.gain_pct, c=r.target_difficulty, cmap="viridis", s=18, alpha=0.8)
ax.set_xlabel("climate distance $d_{climate}$")
ax.set_ylabel("zero-shot transfer gain (%)")
ax.set_title("GEFCom: 90 directed zone pairs")
ax.grid(alpha=0.25)
fig.colorbar(sc, ax=ax, label="target difficulty (RMSE)")
fig.tight_layout()
fig.savefig(D / "fig_gefcom_climate.png", dpi=150)
print("saved")

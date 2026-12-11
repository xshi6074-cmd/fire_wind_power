"""Plot GEFCom learned climate weights and leave-one-zone-out stability."""

from pathlib import Path
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

D = Path("data/physical")
w = pd.read_csv(D / "gefcom_climate_weights.csv", index_col=0).iloc[:, 0].sort_values()
lozo = pd.read_csv(D / "gefcom_climate_lozo.csv")
fit = pd.read_csv(D / "gefcom_climate_lozo_fit.csv")

fig, ax = plt.subplots(1, 2, figsize=(9, 3.8), gridspec_kw={"width_ratios": [1.4, 1]})
ax[0].barh(w.index, w.values, color="#1f77b4")
ax[0].set_xlabel("learned climate weight")
ax[0].set_title("In-sample weights (GEFCom)")
ax[0].grid(axis="x", alpha=0.25)

ax[1].plot(lozo.held_out_zone, lozo.rho, "o-", label="fixed weights")
ax[1].plot(fit.held_out_zone, fit.rho_test, "s--", label="weights fit on other zones")
ax[1].axhline(-0.455, color="k", lw=1, ls=":", label="baseline -0.455")
ax[1].set_xlabel("held-out zone")
ax[1].set_ylabel("Spearman rho")
ax[1].set_title("Leave-one-zone-out")
ax[1].legend(fontsize=7)
ax[1].grid(alpha=0.25)
fig.tight_layout()
fig.savefig(D / "fig_gefcom_weights.png", dpi=150)
print("saved")

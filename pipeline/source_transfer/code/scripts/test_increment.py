import sys
import numpy as np
import pandas as pd
from scipy.signal import welch

sys.path.insert(0, ".")
from src.block1 import synthetic_v2 as sv

site, farm = "kelmarsh", "Kelmarsh"
era5 = pd.read_parquet(f"data/raw/era5/openmeteo_{site}_2016_2024.parquet")
real = pd.read_parquet(f"data/kp_contract/scada_{site}.parquet")
real["timestamp_utc"] = pd.to_datetime(real.timestamp_utc, utc=True)
r = real.groupby("timestamp_utc").wind_speed_ms.mean().dropna()
r = r[r.index < pd.Timestamp("2023-08-02", tz="UTC")]

obs_h = r.resample("1h").mean()
era5["timestamp_utc"] = pd.to_datetime(era5.timestamp_utc).dt.tz_localize("UTC")
era_h = era5.set_index("timestamp_utc").ws100_ms.resample("1h").mean()
j = pd.concat([era_h.rename("era"), obs_h.rename("obs")], axis=1).dropna()
a, b = np.polyfit(j.era, j.obs, 1)
era5["ws100_ms"] = a * era5.ws100_ms + b

params = pd.read_csv("data/qa/nwp_error_by_lead.csv")
params = params[params.farm == farm]
ar1 = pd.read_csv("data/qa/nwp_error_ar1.csv")
params = params.merge(ar1[ar1.farm == farm][["lead_h", "ar1"]], on="lead_h", how="left")
target = float(np.diff(r).std())
scale = 1.0
for _ in range(3):
    syn = sv.generate_increment(era5, params, r.to_numpy(), scale=scale)
    scale *= target / float(np.diff(syn.truth).std())
print("scale", round(scale, 3))


def slope(x):
    f, p = welch(x - x.mean(), fs=1 / 600, nperseg=2048)
    m = (f > 1e-5) & (f < 1e-3)
    return np.polyfit(np.log10(f[m]), np.log10(p[m]), 1)[0]


for name, x in (("synth", syn.truth.to_numpy()), ("real", r.to_numpy())):
    d = np.abs(np.diff(x))
    print(name, "q99", round(float(np.quantile(x, .99)), 3),
          "ramp_std", round(float(np.diff(x).std()), 3),
          "ramp_q99", round(float(np.quantile(d, .99)), 3),
          "lag1", round(float(np.corrcoef(x[:-1], x[1:])[0, 1]), 3),
          "slope", round(slope(x), 3))

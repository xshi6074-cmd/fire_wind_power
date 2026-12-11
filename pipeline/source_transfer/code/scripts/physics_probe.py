"""Behavioral physics probe: how the adapter corrects the NWP baseline.

correction = predicted wind - NWP wind (GEFS)
error      = predicted wind - observed wind
Binned by NWP wind, direction, temperature and lead, for target-only vs mix25.
"""

from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path("/data/dj/wind-agent/runs")
OUT = ROOT / "physics_probe"
OUT.mkdir(exist_ok=True)
REF = ROOT / "cold24" / "full_eval" / "points" / "frozen__W_DIRECT__chronos2.parquet"
GEFS = Path("/data/dj/wind-agent/data/kp_contract/gefs/gefs_2023_uv_met.parquet")
RUNS = {
    "target": ROOT / "cold24_p_only3k" / "eval" / "W_NWP_ERROR__chronos2__attn_qkvo__D30_H144__ep30p5min3cap30000" / "points_val.parquet",
    "mix25": ROOT / "cold24_p_mix_seed911" / "eval" / "W_NWP_ERROR__chronos2__attn_qkvo__D30_H144__ep30p5min3cap30000" / "points_val.parquet",
}

ref = pd.read_parquet(REF)
ref["origin"] = pd.to_datetime(ref.origin, utc=True)
ref = ref[(ref.farm == "Penmanshiel") & (ref["mask"])]
ref["valid_time"] = ref.origin + pd.to_timedelta((ref.lead_idx + 1) * 10, unit="m")

g = pd.read_parquet(GEFS)
g["init_time"] = pd.to_datetime(g.init_time, utc=True)
g["valid_time"] = g.init_time + pd.to_timedelta(g.lead_time)
g = g[g.farm == "Penmanshiel"].copy()
g["u"] = g.wind_u_80m
g["v"] = g.wind_v_80m
g = g.groupby("valid_time").agg(u=("u", "mean"), v=("v", "mean"),
                                temp=("temperature_80m", "mean"),
                                pres=("pressure_80m", "mean")).reset_index()
g["nwp_ws"] = np.hypot(g.u, g.v)
g["nwp_wd"] = (np.degrees(np.arctan2(-g.u, -g.v)) + 360) % 360
g = g.set_index("valid_time").sort_index()
idx = pd.date_range(g.index.min(), g.index.max(), freq="10min", tz="UTC")
g10 = g.reindex(idx).interpolate("time")
# circular interpolation for direction via u/v
g10["nwp_ws"] = np.hypot(g10.u, g10.v)
g10["nwp_wd"] = (np.degrees(np.arctan2(-g10.u, -g10.v)) + 360) % 360
g10 = g10.reset_index().rename(columns={"index": "valid_time"})
if "valid_time" not in g10.columns:
    g10 = g10.rename(columns={g10.columns[0]: "valid_time"})

rows = []
for name, path in RUNS.items():
    p = pd.read_parquet(path)
    p["origin"] = pd.to_datetime(p.origin, utc=True)
    p = p[p.farm == "Penmanshiel"].copy()
    p["valid_time"] = p.origin + pd.to_timedelta((p.lead_idx + 1) * 10, unit="m")
    m = p.merge(ref[["farm", "turbine", "origin", "lead_idx", "label"]],
                on=["farm", "turbine", "origin", "lead_idx"], how="inner")
    m = m.merge(g10[["valid_time", "nwp_ws", "nwp_wd", "temp", "pres"]],
                on="valid_time", how="left")
    m["model"] = name
    m["correction"] = m.pred - m.nwp_ws
    m["error"] = m.pred - m.label
    m["oracle"] = m.label - m.nwp_ws
    rows.append(m)
d = pd.concat(rows, ignore_index=True)
d.to_parquet(OUT / "probe_samples.parquet", index=False)

d["ws_bin"] = pd.cut(d.nwp_ws, np.arange(0, 22, 1), right=False)
d["wd_sector"] = (d.nwp_wd // 30).astype(int)
d["temp_bin"] = pd.cut(d.temp, [-10, 0, 5, 10, 15, 20, 30], right=False)
d["lead_bin"] = pd.cut((d.lead_idx + 1) / 6, [0, 1, 4, 8, 12, 18, 24], right=True)

def agg(by):
    return (d.groupby(["model"] + by)
              .agg(n=("correction", "size"),
                   corr_mean=("correction", "mean"),
                   corr_std=("correction", "std"),
                   err_mean=("error", "mean"),
                   err_rmse=("error", lambda s: float(np.sqrt((s ** 2).mean()))),
                   oracle=("oracle", "mean"))
              .reset_index())

for name, by in (("ws", ["ws_bin"]), ("wd", ["wd_sector"]),
                 ("temp", ["temp_bin"]), ("lead", ["lead_bin"])):
    agg(by).to_csv(OUT / f"probe_by_{name}.csv", index=False)

print(d.groupby("model").agg(n=("correction", "size"),
                              corr=("correction", "mean"),
                              rmse=("error", lambda s: float(np.sqrt((s ** 2).mean()))) ))
print("saved", OUT)

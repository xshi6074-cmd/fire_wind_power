"""WP1: GEFS NWP error statistics on the training period (Jan-Aug 2023).

Outputs bias/std/RMSE and AR(1) by lead hour, error spread by wind bin and
month, plus a small figure. Test-period (Sep 1+) rows are excluded.
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "qa"
TRAIN_END = pd.Timestamp("2023-09-01", tz="UTC")


def farm_obs() -> pd.DataFrame:
    frames = []
    for site, farm in (("kelmarsh", "Kelmarsh"), ("penmanshiel", "Penmanshiel")):
        s = pd.read_parquet(ROOT / "data" / "kp_contract" / f"scada_{site}.parquet")
        s["timestamp_utc"] = pd.to_datetime(s.timestamp_utc, utc=True)
        g = s.groupby("timestamp_utc").wind_speed_ms.mean().rename("obs").reset_index()
        g = g.rename(columns={"timestamp_utc": "valid_time"})
        g["farm"] = farm
        frames.append(g)
    return pd.concat(frames, ignore_index=True)


def forecast() -> pd.DataFrame:
    g = pd.read_parquet(ROOT / "data" / "kp_contract" / "gefs_2023_uv_met.parquet")
    g["init_time"] = pd.to_datetime(g.init_time, utc=True)
    g["valid_time"] = g.init_time + pd.to_timedelta(g.lead_time)
    g["ws"] = np.hypot(g.wind_u_80m, g.wind_v_80m)
    g["wd"] = (np.degrees(np.arctan2(-g.wind_u_80m, -g.wind_v_80m)) + 360) % 360
    out = (g.groupby(["farm", "init_time", "valid_time"])
             .agg(fc=("ws", "mean"), wd=("wd", "mean"),
                  lead_h=("lead_time", lambda s: s.dt.total_seconds().iloc[0] / 3600))
             .reset_index())
    return out


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    fc = forecast()
    obs = farm_obs()
    d = fc.merge(obs, on=["farm", "valid_time"], how="inner")
    d = d[d.valid_time < TRAIN_END].copy()
    d["err"] = d.fc - d.obs
    d["lead_h"] = d.lead_h.round().astype(int)
    d = d[d.lead_h <= 24].copy()
    d["month"] = d.valid_time.dt.month
    d["ws_bin"] = pd.cut(d.obs, np.arange(0, 26, 2), right=False)
    d["wd_sector"] = (d.wd // 45).astype(int)

    by_lead = (d.groupby(["farm", "lead_h"])
                 .agg(n=("err", "size"), bias=("err", "mean"),
                      std=("err", "std"), rmse=("err", lambda s: float(np.sqrt((s ** 2).mean()))))
                 .reset_index())
    # AR(1) of the error at the same lead, across consecutive init days.
    d = d.sort_values(["farm", "lead_h", "valid_time"])
    d["err_lag"] = d.groupby(["farm", "lead_h"]).err.shift(1)
    ar1 = (d.dropna(subset=["err_lag"]).groupby(["farm", "lead_h"])
             .apply(lambda x: x.err.corr(x.err_lag), include_groups=False)
             .rename("ar1").reset_index())

    by_bin = (d.groupby(["farm", "ws_bin"], observed=True)
                .agg(n=("err", "size"), bias=("err", "mean"), std=("err", "std"))
                .reset_index())
    by_month = (d.groupby(["farm", "month"])
                  .agg(n=("err", "size"), bias=("err", "mean"), std=("err", "std"))
                  .reset_index())
    by_dir = (d.groupby(["farm", "wd_sector"])
                .agg(n=("err", "size"), bias=("err", "mean"), std=("err", "std"))
                .reset_index())

    by_lead.to_csv(OUT / "nwp_error_by_lead.csv", index=False)
    by_bin.to_csv(OUT / "nwp_error_by_ws.csv", index=False)
    by_month.to_csv(OUT / "nwp_error_by_month.csv", index=False)
    by_dir.to_csv(OUT / "nwp_error_by_dir.csv", index=False)
    ar1.to_csv(OUT / "nwp_error_ar1.csv", index=False)

    summary = {
        "rows": int(len(d)),
        "period": ["2023-01-01", "2023-08-31"],
        "by_lead": by_lead.round(4).to_dict("records"),
        "ar1": ar1.round(4).to_dict("records"),
        "note": "lead_h is lead from 00Z init; GEFS is 3-hourly, interpolate for 10-min use",
    }
    (OUT / "nwp_error_stats.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")

    fig, ax = plt.subplots(1, 2, figsize=(10, 3.5))
    for farm, g in by_lead.groupby("farm"):
        ax[0].plot(g.lead_h, g.rmse, marker="o", label=farm)
        ax[1].plot(g.lead_h, g.bias, marker="o", label=farm)
    ax[0].set_title("GEFS wind RMSE by lead"); ax[1].set_title("GEFS wind bias by lead")
    for a in ax:
        a.set_xlabel("lead (h)"); a.grid(alpha=.3); a.legend()
    fig.tight_layout(); fig.savefig(OUT / "nwp_error_summary.png", dpi=130)
    print(by_lead.round(3).to_string(index=False))
    print("rows", len(d))


if __name__ == "__main__":
    main()

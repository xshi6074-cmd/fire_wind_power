"""External scoring for the K&P fine-tune arms (protocol per wind_forecast_baseline.xlsx).

Wind: RMSE/MAE in m/s. Power: nRMSE (RMSE / rated 2050 kW) and MAE in kW.
Per-turbine first, then equal-weight farm average; both farms reported
separately. Common mask: only points with mask==1 are scored; prediction
failures are counted and reported, never silently dropped from denominators.
Lead bands: (0,1] / (1,6] / (6,12] / (12,24] h. Point scores only; no
probabilistic aggregation without native joint samples.
"""

import numpy as np
import pandas as pd

BAND_EDGES_H = [(0, 1), (1, 6), (6, 12), (12, 24)]
STEP_MIN = 10


def _band_of(lead_idx):
    h = (lead_idx + 1) * STEP_MIN / 60.0
    for lo, hi in BAND_EDGES_H:
        if lo < h <= hi:
            return f"({lo},{hi}]h"
    return "out"


def per_point_frame(ok_records, preds, failures):
    """ok_records: windows the model predicted successfully; preds: (N,144)
    aligned with ok_records; failures: list of (record, reason), kept for the
    failure-rate denominator and never dropped silently."""
    rows = []
    for rec, pred in zip(ok_records, preds):
        for j in range(pred.shape[0]):
            rows.append({"farm": rec["farm"], "turbine": rec["turbine"],
                         "origin": rec["origin"], "lead_idx": j,
                         "pred": float(pred[j]), "label": float(rec["label"][j]),
                         "mask": bool(rec["label_mask"][j])})
    df = pd.DataFrame(rows)
    return df, failures


def score(df, n_failures, n_windows, block):
    is_power = block.startswith("P_")
    rated = 2050.0
    out = {"block": block, "n_windows": int(n_windows), "n_failures": int(n_failures),
           "failure_rate": float(n_failures / max(n_windows, 1)), "farms": {}}
    scored = df[df["mask"]]
    for farm, fg in scored.groupby("farm"):
        farm_entry = {"turbines": {}, "overall": None}
        per_turbine = []
        for turbine, tg in fg.groupby("turbine"):
            err = tg["pred"] - tg["label"]
            m = {"rmse": float(np.sqrt(np.mean(err ** 2))), "mae": float(np.mean(np.abs(err))),
                 "n_points": int(len(tg))}
            if is_power:
                m["nrmse"] = m["rmse"] / rated
            bands = {}
            for band, bg in tg.groupby(tg["lead_idx"].map(_band_of)):
                be = bg["pred"] - bg["label"]
                b = {"rmse": float(np.sqrt(np.mean(be ** 2))), "mae": float(np.mean(np.abs(be))),
                     "n_points": int(len(bg))}
                if is_power:
                    b["nrmse"] = b["rmse"] / rated
                bands[band] = b
            m["bands"] = bands
            farm_entry["turbines"][turbine] = m
            per_turbine.append(m)
        keys = ["nrmse", "rmse", "mae"] if is_power else ["rmse", "mae"]
        farm_entry["overall"] = {k: float(np.mean([t[k] for t in per_turbine])) for k in keys}
        farm_entry["n_turbines"] = len(per_turbine)
        out["farms"][farm] = farm_entry
    return out

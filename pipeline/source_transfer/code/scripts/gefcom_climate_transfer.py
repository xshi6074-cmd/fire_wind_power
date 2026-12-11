"""Climate-only transfer validation on GEFCom2014 zones.

Zero-shot source model -> target zone, vs target-only model.
Gain = target_only_RMSE - source_zero_shot_RMSE (positive = source helps).
Then correlate gain with climate distance.
"""

from pathlib import Path
import json

import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "cleaned" / "gefcom" / "gefcom_zone1_10.parquet"
FEAT = ROOT / "data" / "physical" / "gefcom_zone_features.csv"
OUT = ROOT / "data" / "physical"
TRAIN_FRAC = 0.75


def zone_frame(g: pd.DataFrame) -> pd.DataFrame:
    g = g.sort_values("timestamp_utc").set_index("timestamp_utc")
    ws = g.nwp_ws
    wd = np.deg2rad(g.nwp_wdir)
    f = pd.DataFrame(index=g.index)
    f["ws"] = ws
    f["sin"] = np.sin(wd)
    f["cos"] = np.cos(wd)
    for lag in (1, 2, 3, 6, 12, 24):
        f[f"ws_l{lag}"] = ws.shift(lag)
    f["ws_m6"] = ws.rolling(6).mean()
    f["ws_m24"] = ws.rolling(24).mean()
    f["ws_s24"] = ws.rolling(24).std()
    f["target"] = g.power_norm.shift(-1)
    return f.dropna()


def main() -> None:
    d = pd.read_parquet(DATA)
    frames = {int(z): zone_frame(g) for z, g in d.groupby("zone")}
    feats = pd.read_csv(FEAT, index_col=0)
    scales = {
        "ws_mean": 1.0, "weibull_A": 1.0, "weibull_k": 0.5,
        "seasonal_amp": 0.5, "diurnal_amp": 0.5, "ramp_q95": 0.5,
        "ramp_q99": 1.0, "ac1": 0.05, "ac6": 0.05, "ac144": 0.05,
        "psd_slope": 0.2,
    }
    cols = list(scales)

    rows = []
    for s in frames:
        fs = frames[s]
        n = int(len(fs) * TRAIN_FRAC)
        src = fs.iloc[:n]
        src_model = make_pipeline(StandardScaler(), Ridge(alpha=1.0))
        src_model.fit(src.drop(columns=["target"]), src.target)
        for t in frames:
            if t == s:
                continue
            ft = frames[t]
            test = ft.iloc[n:]
            target_only = make_pipeline(StandardScaler(), Ridge(alpha=1.0))
            target_only.fit(ft.iloc[:n].drop(columns=["target"]), ft.iloc[:n].target)
            y = test.target.to_numpy()
            rmse_t = float(np.sqrt(np.mean((target_only.predict(test.drop(columns=["target"])) - y) ** 2)))
            rmse_s = float(np.sqrt(np.mean((src_model.predict(test.drop(columns=["target"])) - y) ** 2)))
            diff = np.abs(feats.loc[s, cols].to_numpy(float) - feats.loc[t, cols].to_numpy(float))
            dclim = float(np.sqrt(np.mean((diff / np.array([scales[c] for c in cols])) ** 2)))
            rows.append(dict(source=s, target=t, rmse_target=rmse_t, rmse_source=rmse_s,
                             gain_pct=100 * (rmse_t - rmse_s) / rmse_t, d_climate=dclim,
                             target_difficulty=rmse_t))
    r = pd.DataFrame(rows)
    r.to_csv(OUT / "gefcom_climate_transfer.csv", index=False)
    rho, p = spearmanr(r.d_climate, r.gain_pct)
    rho_t, p_t = spearmanr(r.target_difficulty, r.gain_pct)

    # partial correlation controlling target difficulty
    def residual(a, b):
        m = make_pipeline(StandardScaler(), Ridge(alpha=1.0))
        m.fit(b.to_numpy().reshape(-1, 1), a)
        return a - m.predict(b.to_numpy().reshape(-1, 1))
    pr, pp = spearmanr(residual(r.gain_pct, r.target_difficulty),
                       residual(r.d_climate, r.target_difficulty))
    print(f"n={len(r)} d_climate rho={rho:.3f} p={p:.3g}; difficulty rho={rho_t:.3f}; "
          f"partial rho={pr:.3f} p={pp:.3g}")
    print(r.groupby('source').gain_pct.mean().round(2).to_string())
    (OUT / "gefcom_climate_transfer.json").write_text(json.dumps({
        "n": len(r), "spearman_d_climate": float(rho), "p": float(p),
        "spearman_difficulty": float(rho_t), "partial_rho": float(pr), "partial_p": float(pp),
    }, indent=1))


if __name__ == "__main__":
    main()

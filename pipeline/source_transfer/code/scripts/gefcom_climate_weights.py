"""GEFCom climate-distance sensitivity, bootstrap, leave-one-zone-out and weights."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import differential_evolution
from scipy.stats import spearmanr

D = Path("data/physical")
PAIRS = pd.read_csv(D / "gefcom_climate_transfer.csv")
FEAT = pd.read_csv(D / "gefcom_zone_features.csv", index_col=0)
COLS = ["ws_mean", "weibull_A", "weibull_k", "seasonal_amp", "diurnal_amp",
        "ramp_q95", "ramp_q99", "ac1", "ac6", "ac144", "psd_slope"]
BASE_SCALE = {"ws_mean": 1.0, "weibull_A": 1.0, "weibull_k": 0.5,
              "seasonal_amp": 0.5, "diurnal_amp": 0.5, "ramp_q95": 0.5,
              "ramp_q99": 1.0, "ac1": 0.05, "ac6": 0.05, "ac144": 0.05,
              "psd_slope": 0.2}
ZONES = sorted(FEAT.index.tolist())
SCALE = np.array([BASE_SCALE[c] for c in COLS])
A = FEAT.loc[PAIRS.source, COLS].to_numpy(float)
B = FEAT.loc[PAIRS.target, COLS].to_numpy(float)
D2 = ((A - B) / SCALE) ** 2  # pairs x features
Y = PAIRS.gain_pct.to_numpy(float)


def d_from_w(w: np.ndarray, idx=None) -> np.ndarray:
    m = D2 if idx is None else D2[idx]
    return np.sqrt(m @ w / w.sum())


def rho_w(w: np.ndarray, idx=None) -> float:
    m = D2 if idx is None else D2[idx]
    y = Y if idx is None else Y[idx]
    return float(spearmanr(np.sqrt(m @ w / w.sum()), y)[0])


def fit_weights(idx) -> tuple[np.ndarray, float]:
    def obj(theta):
        w = np.exp(theta - theta.max())
        return rho_w(w, idx)  # minimize rho (more negative better)
    res = differential_evolution(obj, [(-2, 2)] * len(COLS), seed=1,
                                 maxiter=120, popsize=8, tol=1e-3, polish=True)
    w = np.exp(res.x - res.x.max())
    return w / w.sum(), float(res.fun)


def main() -> None:
    w0 = np.ones(len(COLS))
    base_rho = rho_w(w0)
    print("baseline rho", round(base_rho, 4))

    sens = []
    for i, c in enumerate(COLS):
        for mult in (0.5, 2.0):
            w = w0.copy()
            # equivalent to scaling feature i: weight 1/mult^2
            w[i] = 1.0 / mult ** 2
            sens.append((c, mult, rho_w(w)))
    sens = pd.DataFrame(sens, columns=["feature", "scale_mult", "rho"])
    sens.to_csv(D / "gefcom_climate_scale_sensitivity.csv", index=False)
    print("scale rho range", round(sens.rho.min(), 3), round(sens.rho.max(), 3))

    rng = np.random.default_rng(7)
    boot = []
    for _ in range(1000):
        zs = rng.choice(ZONES, size=len(ZONES), replace=True)
        idx = np.where(PAIRS.source.isin(zs) & PAIRS.target.isin(zs))[0]
        if len(idx) >= 10:
            boot.append(rho_w(w0, idx))
    boot = np.array(boot)
    print("bootstrap 95%", np.percentile(boot, [2.5, 97.5]).round(3), "n", len(boot))

    lozo = []
    for z in ZONES:
        idx = np.where((PAIRS.source != z) & (PAIRS.target != z))[0]
        lozo.append((z, rho_w(w0, idx), len(idx)))
    lozo = pd.DataFrame(lozo, columns=["held_out_zone", "rho", "n"])
    lozo.to_csv(D / "gefcom_climate_lozo.csv", index=False)
    print("LOZO rho range", round(lozo.rho.min(), 3), round(lozo.rho.max(), 3))

    w_all, rho_all = fit_weights(None)
    print("in-sample learned rho", round(rho_all, 3))
    print(pd.Series(w_all, index=COLS).sort_values(ascending=False).round(3).to_string())

    lozo_fit = []
    for z in ZONES:
        tr = np.where((PAIRS.source != z) & (PAIRS.target != z))[0]
        te = np.where((PAIRS.source == z) | (PAIRS.target == z))[0]
        w, _ = fit_weights(tr)
        lozo_fit.append((z, rho_w(w, te), len(te)))
    lozo_fit = pd.DataFrame(lozo_fit, columns=["held_out_zone", "rho_test", "n_test"])
    lozo_fit.to_csv(D / "gefcom_climate_lozo_fit.csv", index=False)
    print("LOZO-fit test rho mean", round(lozo_fit.rho_test.mean(), 3),
          "range", round(lozo_fit.rho_test.min(), 3), round(lozo_fit.rho_test.max(), 3))

    out = {
        "baseline_rho": base_rho,
        "bootstrap_ci95": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
        "lozo_rho_range": [float(lozo.rho.min()), float(lozo.rho.max())],
        "learned_weights": {c: float(w_all[i]) for i, c in enumerate(COLS)},
        "learned_rho_in_sample": rho_all,
        "lozo_fit_test_rho_mean": float(lozo_fit.rho_test.mean()),
        "lozo_fit_test_rho_range": [float(lozo_fit.rho_test.min()), float(lozo_fit.rho_test.max())],
    }
    (D / "gefcom_climate_weights.json").write_text(json.dumps(out, indent=1))
    pd.Series(out["learned_weights"]).sort_values(ascending=False).to_csv(D / "gefcom_climate_weights.csv")


if __name__ == "__main__":
    main()

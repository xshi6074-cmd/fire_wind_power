"""Visible vs test bias of the GEFS-driven cold P_phy."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from coldstart_gefs import COLD, gefs_by_farm, hub_weather, windows  # noqa: E402

RATED = 2050.0


def main() -> None:
    weather = gefs_by_farm()
    w = hub_weather(weather["Penmanshiel"], 59.0)
    frame_all = None
    from coldstart_gefs import farm_frame

    for win in windows():
        if win["id"] == "W4_autumn":
            continue
        curve = pd.read_parquet(COLD / win["id"] / "penmanshiel" / "power_curve.parquet")
        f0 = farm_frame("penmanshiel", w, curve, ["p_phy_norm", "v_eq", "rho", "temp_c",
                                                   "p_lag_1h_norm", "p_lag_24h_norm",
                                                   "hour", "month", "day_of_year"], factor=1.0)
        vis0 = f0[(f0.timestamp_utc >= win["visible_start"]) & (f0.timestamp_utc < win["visible_end"])]
        factor = float(np.clip(vis0.p_obs_kw.sum() / vis0.p_phy_kw.sum(), 0.8, 1.3))
        f = farm_frame("penmanshiel", w, curve, ["p_phy_norm", "v_eq", "rho", "temp_c",
                                                 "p_lag_1h_norm", "p_lag_24h_norm",
                                                 "hour", "month", "day_of_year"], factor=factor)
        vis = f[(f.timestamp_utc >= win["visible_start"]) & (f.timestamp_utc < win["visible_end"])]
        test = f[(f.timestamp_utc >= win["test_start"]) & (f.timestamp_utc < win["test_end"])]
        print(f"[{win['id']}] factor={factor:.3f} "
              f"visible bias={(vis.p_phy_kw-vis.p_obs_kw).mean():+.0f} "
              f"test bias={(test.p_phy_kw-test.p_obs_kw).mean():+.0f} "
              f"visible wind={vis.v_eq.mean():.2f} test wind={test.v_eq.mean():.2f}")


if __name__ == "__main__":
    main()

"""Audit the cold-start P_phy: is the curve evaluated in the same wind domain?"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from coldstart_gefs import COLD, gefs_by_farm, hub_weather, windows  # noqa: E402


def main() -> None:
    weather = gefs_by_farm()
    gefs = hub_weather(weather["Penmanshiel"], 59.0)
    for w in windows():
        if w["id"] == "W4_autumn":
            continue
        p = pd.read_parquet(COLD / w["id"] / "penmanshiel" / "p_phy_2023.parquet")
        p = p.set_index("timestamp_utc")
        vis = p[(p.index >= w["visible_start"]) & (p.index < w["visible_end"])]
        g = gefs[(gefs.index >= w["visible_start"]) & (gefs.index < w["visible_end"])]
        joined = vis[["v_eq_ms", "p_phy_wake_kw"]].join(g[["v_eq"]], how="inner").dropna()
        if len(joined) == 0:
            print(w["id"], "no overlap")
            continue
        corr = joined.v_eq_ms.corr(joined.v_eq)
        ratio = joined.v_eq.mean() / joined.v_eq_ms.mean()
        print(f"[{w['id']}] n={len(joined):,} "
              f"era5_v_eq={joined.v_eq_ms.mean():.2f}±{joined.v_eq_ms.std():.2f} "
              f"gefs_v_eq={joined.v_eq.mean():.2f}±{joined.v_eq.std():.2f} "
              f"ratio={ratio:.3f} corr={corr:.3f}")
        curve = pd.read_parquet(COLD / w["id"] / "penmanshiel" / "power_curve.parquet")
        for name, v in (("era5", joined.v_eq_ms.to_numpy()), ("gefs", joined.v_eq.to_numpy())):
            pw = np.interp(v, curve.ws_ms, curve.power_kw)
            print(f"    {name}: mean P_phy/unit={pw.mean():.0f} kW, "
                  f"p95={np.percentile(pw, 95):.0f}")


if __name__ == "__main__":
    main()

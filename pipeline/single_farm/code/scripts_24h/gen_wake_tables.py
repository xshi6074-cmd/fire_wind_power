# -*- coding: utf-8 -*-
"""Generate per-turbine wake-corrected effective wind speed tables (arm 1:
"NWP + wake-corrected baseline"), 2026-12-01.

PyWake NOJ with the REAL layouts (turbine_params.yaml, teammate branch
task/cold_start/align-20261128 @ configs/). Exports WS_eff per turbine -
NOT the teammate's farm-power/wake_loss table (whose cube-root free-wind
back-inversion is not a valid per-turbine wind correction).

Leakage discipline: the table depends ONLY on fixed metadata (layout, rotor
diameter, hub height) and PREDETERMINED physical parameters (CT=0.8 const,
k=0.075, ti=0.06 - teammate physical.yaml values); no SCADA, no fitted
curves, no ERA5, nothing time-varying. The placeholder power curve required
by PyWake's WindTurbine object does not influence WS_eff under NOJ (deficit
depends on CT only) and is recorded as unused-for-WS_eff.

Output: wake_tables/{farm}.npz (wd_grid, ws_grid, ws_eff[n_wt, n_wd, n_ws])
+ wake_tables/meta.json.
"""
import json
import os
from pathlib import Path

import numpy as np
import yaml

import py_wake
from py_wake import NOJ
from py_wake.site import UniformSite
from py_wake.wind_turbines import WindTurbine
from py_wake.wind_turbines.power_ct_functions import PowerCtTabular

OUT = Path(os.environ.get("KP_WAKE_DIR", "wake_tables"))
OUT.mkdir(parents=True, exist_ok=True)
_repo = Path(os.environ.get("KP_COLDSTART_REPO", Path(__file__).resolve().parents[4]))
_tp = _repo / "pipeline/source_transfer/code/configs/turbine_params.yaml"
if not _tp.exists():
    raise SystemExit(f"turbine_params.yaml not found at {_tp}; set "
                     "KP_COLDSTART_REPO to the repo checkout")
TP = yaml.safe_load(open(_tp, encoding="utf-8"))
K_JENSEN = 0.075   # teammate physical.yaml wake.k
TI = 0.06          # teammate UniformSite ti
CT_CONST = 0.8     # teammate build_wake_table ct
WD = np.arange(0, 360, 5, dtype=float)
WS = np.arange(0, 25.0 + 0.25, 0.5, dtype=float)

meta = {"pywake_version": py_wake.__version__,
        "model": "NOJ", "k": K_JENSEN, "ti": TI, "ct_const": CT_CONST,
        "wd_step_deg": 5, "ws_step_ms": 0.5, "ws_max_ms": 25.0,
        "ws_eff_definition": "PyWake SimulationResult.WS_eff per turbine "
                             "(rotor effective wind speed, hub-height inflow)",
        "source": "layouts/params from xshi6074-cmd/fire_wind_power branch "
                  "task/cold_start/align-20261128 configs/turbine_params.yaml "
                  "+ physical.yaml (fetched 2026-12-01); placeholder power "
                  "curve does not affect WS_eff under NOJ",
        "leakage": "no SCADA/ERA5/fitted curves; fixed metadata + "
                   "predetermined physics only",
        "farms": {}}

for farm_key in ("kelmarsh", "penmanshiel"):
    cfg = TP[farm_key]
    xs = np.array([t["x"] for t in cfg["layout"]])
    ys = np.array([t["y"] for t in cfg["layout"]])
    ids = [t["id"] for t in cfg["layout"]]
    # hub heights differ per turbine (KWF3/6); NOJ WindTurbine is single-type
    # here - use the nominal hub height and record the approximation
    wt = WindTurbine(cfg["model"], cfg["rotor_diameter"], cfg["hub_height"],
                     PowerCtTabular(np.array([0.0, 3.0, 12.0, 25.0, 30.0]),
                                    np.array([0.0, 0.0, 2050e3, 2050e3, 0.0]),
                                    "W", np.full(5, CT_CONST)))
    model = NOJ(UniformSite(p_wd=[1], ti=TI), wt, k=K_JENSEN)
    sim = model(xs, ys, wd=WD, ws=WS)
    ws_eff = sim.WS_eff.values  # this pywake version: (n_wt, n_wd, n_ws)
    np.savez(OUT / f"{farm_key}.npz",
             wd=WD, ws=WS, ws_eff=ws_eff,
             turbine_ids=np.array(ids))
    meta["farms"][farm_key] = {
        "n_turbines": len(ids), "turbine_ids": ids,
        "hub_height_nominal": cfg["hub_height"],
        "per_turbine_z": [t["z"] for t in cfg["layout"]],
        "approximation": "single nominal hub height for all turbines "
                         "(KWF3/KWF6 are 68.5 m vs 78.5 m nominal); recorded, "
                         "affects inflow height by 10 m for 2/6 K turbines"}
    print(farm_key, "ws_eff shape", ws_eff.shape, flush=True)

(OUT / "meta.json").write_text(json.dumps(meta, indent=1))
print("done ->", OUT)

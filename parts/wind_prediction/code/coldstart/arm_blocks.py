"""Ablation arm data paths (2026-12-01): "NWP+wake-corrected baseline" and
"data cleaning". Wraps the authoritative WindowMaker; fm_finetune data.py is
not modified.

Arm WAKE (NWP+wake baseline): per-turbine baseline b_i(t) = PyWake-NOJ
WS_eff lookup (wake_tables/<farm>.npz, fixed layout+physics, see
gpu-watch/physics-cleaning/wake_tables/meta.json) evaluated at the NWP
speed/direction AVAILABLE for time t under the same +7h/issue selection the
residual uses (history: same-origin-available runs per timestamp; future:
the origin's own run). Residual r = y_SCADA - b; inputs keep the original
NWP information: r = (y - nwp) + (nwp - b); restore = b_future. Future
direction comes ONLY from available NWP (never SCADA direction/power/state).
No wake term is applied anywhere else (power mapping stays the D-fit SCADA
wind->power curve on the PREDICTED SCADA-scale wind).

Arm CLEAN (data cleaning): causal hard-rule masks (coldstart/cleaning.py,
teammate-rule port) applied to LABELS ONLY: wind labels at wind-invalid
times are masked out of loss/selection; model inputs are unchanged; report
truth/keys/mask are the original float64 common set (cleaning never rewrites
report truth). L3 whole-frame statistics stay diagnostic-only.

Identity (checked in leakage_checks): pred_addback(wake) = pred + b and
r + b == y at observed points; b unchanged when post-origin SCADA is
perturbed; b unchanged when unpublished NWP batches are perturbed.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

from fm_finetune import configs as C
from fm_finetune.data import (GEFS_DIR, RELEASE_LAG, RUN_SPAN, STATIC,
                              STEP_NS, WindowMaker, load_run)
from coldstart.cleaning import cleaning_masks, masks_for


def run_tag(wind_arm=None, cleaning=None):
    """Single source of the run-dir/eval-dir suffix for all entry points."""
    t = f"__arm-{wind_arm}" if wind_arm else ""
    if cleaning and cleaning != "original":
        t += f"__cl-{cleaning}"
    return t


def make_window_maker(wind_arm=None, cleaning=None, stage="train"):
    """Unified data factory for BOTH bases and all arms/cleaning settings.
    wind_arm: None|'wake'; cleaning: original|teammate|causal;
    stage: train (D-internal label filtering active) | report (untouched)."""
    cleaning = cleaning or "original"
    if not wind_arm and cleaning == "original":
        return WindowMaker("W_NWP_ERROR", C.SHARED["history_points"],
                           C.SHARED["future_points"])
    return ArmWindowMaker(wind_arm or "none", cleaning=cleaning,
                          stage=stage)

WAKE_DIR = Path("/data2/zian/kp_runs/coldstart-24h-20261201/wake_tables")
FARM_KEY = {"Kelmarsh": "kelmarsh", "Penmanshiel": "penmanshiel"}


def _uv_grid(run_df):
    """Ensemble vector-mean u/v on the 10-min grid: (start_ns, u, v)."""
    df = run_df.copy()
    df["lead_time"] = pd.to_timedelta(df["lead_time"])
    u = df.pivot_table(index="lead_time", columns="ensemble_member",
                       values="wind_u_80m")
    v = df.pivot_table(index="lead_time", columns="ensemble_member",
                       values="wind_v_80m")
    grid = pd.timedelta_range(u.index.min(), u.index.max(), freq="10min")
    u = u.reindex(grid).interpolate(method="time", limit_direction="both")
    v = v.reindex(grid).interpolate(method="time", limit_direction="both")
    return (int(u.index.min() / pd.Timedelta("1ns")),
            u.mean(axis=1).to_numpy(), v.mean(axis=1).to_numpy())


class AvailableNWP:
    """Speed+direction with EXACTLY the availability selection of
    WindowMaker.nwp_for_origin (same issue+7h cap, same run-span rule)."""

    def __init__(self, maker):
        self.maker = maker
        self._cache = {}

    def bundle(self, farm, origin_ns):
        key = (farm, int(origin_ns))
        if key in self._cache:
            return self._cache[key]
        out = None
        init = self.maker.issue(farm).get(int(origin_ns))
        if init is not None:
            s0, u_f, v_f = _uv_grid(load_run(farm, init))
            lo = origin_ns + STEP_NS - init
            idx0 = (lo - s0) // STEP_NS
            if idx0 >= 0 and idx0 + 144 <= len(u_f):
                fut_u = u_f[idx0:idx0 + 144]
                fut_v = v_f[idx0:idx0 + 144]
                hist_times = origin_ns - (431 - np.arange(432)) * STEP_NS
                inits = self.maker.run_inits(farm)
                cap = origin_ns - int(RELEASE_LAG / pd.Timedelta("1ns"))
                j_cap = np.searchsorted(inits, cap, side="right") - 1
                j_le = np.searchsorted(inits, hist_times, side="right") - 1
                j = np.minimum(j_le, j_cap)
                ok = (j >= 0) & (inits[np.maximum(j, 0)]
                                 >= hist_times - int(RUN_SPAN / pd.Timedelta("1ns")))
                h_u = np.full(432, np.nan)
                h_v = np.full(432, np.nan)
                for uj in np.unique(j[ok]):
                    sel = np.where(j == uj)[0]
                    i_ns = inits[uj]
                    s0h, u_h, v_h = _uv_grid(load_run(farm, i_ns))
                    li = (hist_times[sel] - i_ns - s0h) // STEP_NS
                    in_r = (li >= 0) & (li < len(u_h))
                    h_u[sel[in_r]] = u_h[li[in_r]]
                    h_v[sel[in_r]] = v_h[li[in_r]]
                    ok[sel[~in_r]] = False
                if ok.all() and np.isfinite(fut_u).all():
                    out = {"hist_u": h_u, "hist_v": h_v,
                           "fut_u": fut_u, "fut_v": fut_v}
        self._cache[key] = out
        return out


class ArmWindowMaker:
    """arm in {"wake", "clean"}; same window geometry/keys as the mainline.

    stage: "train" (training/selection windows - cleaning masks apply to
    D-internal targets) or "report" (Sep-Oct report windows - the original
    float64 labels and the MAINLINE mask are kept untouched; cleaning never
    changes the report population). The wake baseline applies in every stage
    (it is an input/baseline definition, scored against original truth)."""

    def __init__(self, arm="none", stage="train", cleaning=None):
        # legacy positional aliases: ArmWindowMaker("wake"|"causal"|"clean")
        if arm in ("causal", "clean") and cleaning is None:
            arm, cleaning = "none", "causal"
        assert arm in ("none", "wake")
        assert stage in ("train", "report")
        self.arm = arm
        self.cleaning = cleaning or "original"
        assert self.cleaning in ("original", "teammate", "causal")
        self.stage = stage
        self.base = WindowMaker("W_NWP_ERROR", C.SHARED["history_points"],
                                C.SHARED["future_points"])
        self.nwp = AvailableNWP(self.base)
        self._tables = {}
        self._clean = {}

    def _table(self, farm):
        if farm not in self._tables:
            z = np.load(WAKE_DIR / f"{FARM_KEY[farm]}.npz")
            self._tables[farm] = z
        return self._tables[farm]

    @staticmethod
    def _layout_id(turbine):
        # SCADA names vs PyWake layout ids (both farms skip number 03):
        # Kelmarsh_01..06 <-> KWF1..6 ; Penmanshiel_01,02,04..15 <-> T01..T15
        num = int(turbine.rsplit("_", 1)[1])
        return f"KWF{num}" if turbine.startswith("Kelmarsh") else f"T{num:02d}"

    def _wake_b(self, farm, turbine, uv_h, uv_f):
        z = self._table(farm)
        ti = [str(x) for x in z["turbine_ids"]].index(self._layout_id(turbine))
        tbl = z["ws_eff"][ti]  # (n_wd, n_ws) on wd 0..355
        # periodic direction: extend the grid with 360 == value at 0 so
        # 355..360 interpolates continuously instead of extrapolating
        wd_ext = np.concatenate([z["wd"], [360.0]])
        tbl_ext = np.concatenate([tbl, tbl[:1]], axis=0)
        from scipy.interpolate import RegularGridInterpolator
        interp = RegularGridInterpolator(
            (wd_ext, z["ws"]), tbl_ext, bounds_error=False, fill_value=None)

        def b_of(u, v):
            ws = np.sqrt(u ** 2 + v ** 2)
            wd = (np.degrees(np.arctan2(-u, -v)) + 360.0) % 360.0
            return interp(np.stack([wd, np.clip(ws, 0.0, 25.0)], axis=-1))
        return b_of(uv_h[0], uv_h[1]), b_of(uv_f[0], uv_f[1])

    def _clean_masks(self, turbine):
        if turbine not in self._clean:
            sc = self.base.scada(turbine)
            self._clean[turbine] = masks_for(
                self.cleaning, sc["ns"], sc["wind"], sc["power"],
                sc.get("had_raw_row", np.isfinite(sc["wind"])),
                available=sc.get("available"), turbine_id=turbine)
        return self._clean[turbine]

    def make_window(self, farm, turbine, origin):
        rec, reason = self.base.make_window(farm, turbine, origin)
        if rec is None:
            return None, reason
        origin_ns = int(pd.Timestamp(origin).value)
        if self.arm == "wake":
            bundle = self.nwp.bundle(farm, origin_ns)
            if bundle is None:
                return None, "wake_nwp_missing"
            b_hist, b_fut = self._wake_b(
                farm, turbine,
                (bundle["hist_u"], bundle["hist_v"]),
                (bundle["fut_u"], bundle["fut_v"]))
            nwpb = self.base.nwp_for_origin(farm, origin_ns)
            rec = dict(rec)
            rec["hist"] = rec["hist"] + (nwpb["hist"] - b_hist)
            rec["label"] = rec["label"] + (nwpb["future"] - b_fut)
            rec["restore"] = b_fut
            rec["wake_baseline_future"] = b_fut
        if self.cleaning == "original" or self.stage == "report":
            # original cleaning = mainline masks; report stage always keeps
            # original labels + mainline mask (shared report truth)
            if self.arm == "none":
                return rec, None
            return rec, None
        # cleaning in (teammate, causal), train/select stage only
        if True:
            m = self._clean_masks(turbine)
            fut_times = origin_ns + (1 + np.arange(144)) * STEP_NS
            ns = m["_ns"]
            idx = (fut_times - ns[0]) // STEP_NS
            ok = (idx >= 0) & (idx < len(ns))
            wind_ok = np.zeros(144, dtype=bool)
            wind_ok[ok] = m["wind_ok"][idx[ok]]
            aligned = ok & (ns[np.clip(idx, 0, len(ns) - 1)] == fut_times)
            rec = dict(rec)
            rec["label_mask"] = rec["label_mask"] & wind_ok & aligned
            rec["clean_dropped_future"] = int((~wind_ok & aligned).sum())
        return rec, None


def identity_check(arm_maker, farm, turbine, origin):
    """r + b == y at observed future points (wake arm)."""
    rec, _ = arm_maker.make_window(farm, turbine, origin)
    sc = arm_maker.base.scada(turbine)
    origin_ns = int(pd.Timestamp(origin).value)
    fut_times = origin_ns + (1 + np.arange(144)) * STEP_NS
    idx = (fut_times - sc["ns"][0]) // STEP_NS
    ok = (idx >= 0) & (idx < len(sc["ns"])) & \
        (sc["ns"][np.clip(idx, 0, len(sc["ns"]) - 1)] == fut_times)
    y = np.full(144, np.nan)
    y[ok] = sc["wind"][idx[ok]]
    recon = rec["label"] + rec["restore"]
    d = np.abs(recon[ok] - y[ok])
    return float(np.nanmax(d)) if ok.any() else float("nan")

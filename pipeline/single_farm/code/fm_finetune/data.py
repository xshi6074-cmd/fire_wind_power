"""Window construction for the K&P fine-tune blocks.

Data contract (see kimi-task-three-finetunes.md):
- SCADA keepfirst labels, 10min grid, interval-end timestamps (UTC).
- Origin grid hourly; history 432 points ending at origin; future 144 points
  (origin+10min .. origin+24h]. Split by full label window; the full label
  window must end strictly before the split end (same boundary rule as the
  base-fit partitions: last label < split end), so the latest origin of a
  split is (split end) - 25h.
- GEFS +7h availability: the run selected for an origin is the latest run
  whose assumed available time (init + 7h) is <= origin, as precomputed in the
  frozen issue-runs parquets.
- W_NWP_ERROR history residual: each historical point s uses the latest GEFS
  run with init_time <= s and available time (init+7h) <= origin, i.e. only
  NWP already published before the origin. The used lead and run init_time are
  recorded per point; residuals from different runs are never concatenated
  without these dimensions.
- P_BASE_RESIDUAL uses the verified base-fit contract (see PowerBase):
  future points subtract the same-origin p_base; history point s subtracts
  p_base from the latest origin o <= s-10min whose 24h label window covers s
  (longer-lead fallback across OOF block-boundary gap days; the information
  was published before the training origin in all cases). The used origin and
  lead are recorded per history point. Without KP_BASE_CONTRACT the block
  raises BlockedError instead of fabricating a pairing.
- Common-sample rule (三块共同训练起报): both training and validation draw
  exclusively from the manifest intersection of (farm, turbine, origin) keys
  usable in ALL three blocks (load_common_keys). The manifest must pass
  verify_manifest (fingerprint, coverage, intersection size, spot rebuild)
  before the watcher may dispatch anything.

Performance: SCADA per turbine is held as numpy columns once; NWP ensemble
speed per (farm, run) is computed once and reused across origins/turbines;
history-run choice is vectorized over the 432 history points; the power base
is indexed once per process as (turbine, origin) -> 144 values.
"""

import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pandas as pd

DATA_ROOT = Path(os.environ.get("KP_DATA_ROOT", "/data2/zian/kp_data"))
SCADA_DIR = DATA_ROOT / "scada_keepfirst"
GEFS_DIR = DATA_ROOT / "gefs"
STATIC = {
    "Kelmarsh": {"turbines": [f"Kelmarsh_{i:02d}" for i in range(1, 7)], "rated_kw": 2050.0},
    "Penmanshiel": {"turbines": [f"Penmanshiel_{i:02d}" for i in range(1, 16) if i != 3], "rated_kw": 2050.0},
}
STEP = pd.Timedelta("10min")
STEP_NS = int(STEP / pd.Timedelta("1ns"))
HOUR_NS = int(pd.Timedelta("1h") / pd.Timedelta("1ns"))
DAY_NS = 24 * HOUR_NS
RELEASE_LAG = pd.Timedelta("7h")
RUN_SPAN = pd.Timedelta("72h")


class BlockedError(RuntimeError):
    """Raised when a dependency contract (e.g. base-fit artifacts) is missing."""


def list_turbines():
    out = []
    for farm in STATIC:
        out.extend((farm, t) for t in STATIC[farm]["turbines"])
    return out


def load_scada(turbine):
    """One turbine as numpy columns: ns timestamps, signals, validity."""
    df = pd.read_parquet(SCADA_DIR / f"{turbine}.parquet")
    idx = pd.DatetimeIndex(df.index if df.index.name else df.iloc[:, 0])
    order = np.argsort(idx.values)
    base = {
        "ns": idx.values.astype("datetime64[ns]").astype(np.int64)[order],
        "wind": df["wind_speed_ms"].to_numpy(dtype=np.float64)[order],
        "power": df["power_kw"].to_numpy(dtype=np.float64)[order],
        "row_ok": (df["had_raw_row"] & df["scada_valid"]).to_numpy()[order],
    }
    base["wind_valid"] = base["row_ok"] & np.isfinite(base["wind"])
    base["power_valid"] = base["row_ok"] & np.isfinite(base["power"])
    return base


def load_issue_runs(farm):
    path = GEFS_DIR / f"{farm}_issue_runs.parquet"
    if not path.exists():
        raise FileNotFoundError(f"issue-runs parquet for {farm} not found at {path}")
    df = pd.read_parquet(path)
    init_col = [c for c in df.columns if "init" in c.lower()][0]
    issue_col = [c for c in df.columns if "issue" in c.lower() or "origin" in c.lower()][0]
    return {int(pd.Timestamp(i).value): int(pd.Timestamp(t).value)
            for i, t in zip(pd.to_datetime(df[issue_col]), pd.to_datetime(df[init_col]))}


def load_run(farm, init_ns):
    day = pd.Timestamp(init_ns).strftime("%Y%m%d")
    return pd.read_parquet(GEFS_DIR / farm / f"{day}.parquet")


def nwp_speed_grid(run_df):
    """Ensemble-mean 10min wind speed for one run as (start_ns, values).
    Per-member interpolate u/v, then speed, then member mean (fixed order)."""
    df = run_df.copy()
    df["lead_time"] = pd.to_timedelta(df["lead_time"])
    u = df.pivot_table(index="lead_time", columns="ensemble_member", values="wind_u_80m")
    v = df.pivot_table(index="lead_time", columns="ensemble_member", values="wind_v_80m")
    grid = pd.timedelta_range(u.index.min(), u.index.max(), freq="10min")
    u = u.reindex(grid).interpolate(method="time", limit_direction="both")
    v = v.reindex(grid).interpolate(method="time", limit_direction="both")
    speed = np.sqrt(u.to_numpy() ** 2 + v.to_numpy() ** 2)
    return int(u.index.min() / pd.Timedelta("1ns")), speed.mean(axis=1)


def daily_run_inits_ns(start, stop):
    rng = pd.date_range(pd.Timestamp(start).normalize() - pd.Timedelta("5d"),
                        pd.Timestamp(stop).normalize(), freq="1D", tz="UTC")
    return np.array([int(t.value) for t in rng], dtype=np.int64)


class PowerBase:
    """Reader for the verified base-fit power contract.

    Index per turbine: origin_ns -> p_base array of 144 values covering
    (origin, origin+24h] on the 10min grid. Future points of a window use the
    same-origin array. A history point s uses the latest origin o <= s-10min
    whose 24h window still covers s (o >= s-24h); on OOF block-boundary gap
    days (Apr 30 / Jun 30 / Aug 31, whose origins base-fit excluded because
    their own labels cross a partition boundary) this falls back to the last
    origins before the gap with a longer lead. Every returned point records
    the origin and lead actually used, so residuals from different origins
    are never concatenated without these dimensions.
    """

    FILES = ["oof/power_oof1.parquet", "oof/power_oof2.parquet",
             "oof/power_oof3.parquet", "pred/power_val.parquet"]

    def __init__(self, root):
        self.root = Path(root)
        self._map = {}      # turbine -> {origin_ns: np.array(144)}
        self._origins = {}  # turbine -> sorted np.array of origin_ns

    @classmethod
    def load(cls, root):
        self = cls(root)
        frames = []
        for rel in cls.FILES:
            frames.append(pd.read_parquet(
                self.root / rel,
                columns=["turbine", "origin", "valid_time", "p_base_kw"]))
        df = pd.concat(frames, ignore_index=True)
        df = df.sort_values(["turbine", "origin", "valid_time"])
        for turbine, tg in df.groupby("turbine", sort=False):
            fmap = {}
            for origin, og in tg.groupby("origin", sort=False):
                vals = og["p_base_kw"].to_numpy(dtype=np.float64)
                if len(vals) == 144:
                    fmap[int(pd.Timestamp(origin).value)] = vals
            self._map[str(turbine)] = fmap
            self._origins[str(turbine)] = np.array(sorted(fmap), dtype=np.int64)
        return self

    def future(self, turbine, origin_ns):
        """p_base array (144) for the window's own origin, or None."""
        return self._map.get(turbine, {}).get(int(origin_ns))

    def hist_point(self, turbine, s_ns):
        """(p_base_kw, origin_ns, lead_hours) for history point s, or
        (None, None, None) when no origin's 24h window covers s."""
        fmap = self._map.get(turbine)
        if not fmap:
            return None, None, None
        origins = self._origins[turbine]
        j = int(np.searchsorted(origins, s_ns - STEP_NS, side="right")) - 1
        while j >= 0:
            o = int(origins[j])
            if s_ns - o > DAY_NS:
                break  # earlier origins are even further away
            vals = fmap[o]
            idx = (s_ns - o) // STEP_NS - 1
            if 0 <= idx < 144:
                return float(vals[idx]), o, (s_ns - o) / 3.6e12
            j -= 1
        return None, None, None

    def window_bundle(self, turbine, origin_ns, hp, fp):
        """All base values for one window; None when any point is uncovered."""
        fut = self.future(turbine, origin_ns)
        if fut is None or not np.isfinite(fut).all():
            return None
        hist_times = origin_ns - (hp - 1) * STEP_NS + np.arange(hp) * STEP_NS
        h = np.full(hp, np.nan)
        h_origin = np.zeros(hp, dtype=np.int64)
        h_lead = np.full(hp, np.nan)
        for i, s in enumerate(hist_times):
            pb, o, lead = self.hist_point(turbine, int(s))
            if pb is None or not np.isfinite(pb):
                return None
            h[i], h_origin[i], h_lead[i] = pb, o, lead
        return {"future": fut, "hist": h, "hist_origin": h_origin, "hist_lead_h": h_lead}


def verify_base_contract(root, scada_dir=SCADA_DIR, n_recon=200000, n_scada=200):
    """Verify the delivered base-fit contract before P_BASE_RESIDUAL dispatch.

    Checks: file md5 vs contract/manifest.json; base-fit's own evidence
    (save/reload, reconstruction, val consistency); sampled reconstruction
    p_base + r_p == power_obs; per-origin 144-row alignment with
    valid_time == origin + lead; origin ranges inside Mar-Aug (OOF) and
    Sep-Oct (val), hourly, never touching the Nov-Dec reserve; the history
    origin-selection rule on hand-computed examples including the Apr 30 gap
    fallback and the pre-March no-coverage case; and a SCADA cross-check of
    power_obs_kw and label_valid against the raw keepfirst parquets.
    Returns a report dict; raises BlockedError on any failed check.
    """
    root = Path(root)
    report = {"root": str(root), "checks": {}}

    def fail(msg):
        raise BlockedError(f"base contract verification failed: {msg}")

    manifest_path = root / "contract" / "manifest.json"
    if not manifest_path.exists():
        fail(f"contract manifest missing at {manifest_path}")
    manifest = json.loads(manifest_path.read_text())

    md5s = {}
    for key, rel in [("power_oof1", "oof/power_oof1.parquet"),
                     ("power_oof2", "oof/power_oof2.parquet"),
                     ("power_oof3", "oof/power_oof3.parquet"),
                     ("val_frozen_base", "pred/power_val.parquet")]:
        entry = manifest.get("power_oof", {}).get(key)
        if not entry:
            fail(f"manifest has no power_oof entry for {key}")
        path = Path(entry["path"])
        if not path.exists():
            fail(f"contract file missing: {path}")
        h = hashlib.md5()
        with path.open("rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 22), b""):
                h.update(chunk)
        md5s[key] = h.hexdigest()
        if md5s[key] != entry["md5"]:
            fail(f"md5 mismatch for {key}: {md5s[key]} != {entry['md5']}")
    report["checks"]["md5"] = md5s

    ev_path = root / "evidence" / "evidence_checks.json"
    if not ev_path.exists():
        fail(f"base-fit evidence missing at {ev_path}")
    ev = json.loads(ev_path.read_text())
    reload_ok = {k: v.get("reload_ok") for k, v in ev.get("fit_boundaries", {}).items()}
    if not reload_ok or not all(reload_ok.values()):
        fail(f"base-fit save/reload checks not all passed: {reload_ok}")
    recon_ok = {k: v.get("reconstruction_ok_1e-9")
                for k, v in ev.get("oof_and_reconstruction", {}).items()
                if k.startswith("power_oof")}
    if len(recon_ok) != 3 or not all(recon_ok.values()):
        fail(f"base-fit power reconstruction checks not all passed: {recon_ok}")
    if not ev.get("val_prediction_consistency", {}).get("consistent"):
        fail("base-fit val prediction consistency check not passed")
    report["checks"]["base_evidence"] = {
        "reload_ok": reload_ok, "reconstruction_ok_1e-9": recon_ok,
        "val_consistent": True}

    rng = np.random.default_rng(42)
    frames = {}
    max_recon = 0.0
    for key, rel in [("power_oof1", "oof/power_oof1.parquet"),
                     ("power_oof2", "oof/power_oof2.parquet"),
                     ("power_oof3", "oof/power_oof3.parquet"),
                     ("val_frozen_base", "pred/power_val.parquet")]:
        df = pd.read_parquet(root / rel)
        frames[key] = df
        take = min(n_recon, len(df))
        sample = df.iloc[rng.choice(len(df), size=take, replace=False)]
        diff = (sample["p_base_kw"] + sample["r_p_kw"] - sample["power_obs_kw"]).abs().max()
        max_recon = max(max_recon, float(diff))
        if not diff <= 1e-6:
            fail(f"reconstruction identity violated in {key}: max abs {diff}")
    report["checks"]["reconstruction_max_abs_kw_sampled"] = max_recon

    align = {}
    for key, df in frames.items():
        origins = pd.DatetimeIndex(df["origin"].unique()).sort_values()
        if not (origins.minute == 0).all() or not (origins.second == 0).all():
            fail(f"{key}: non-hourly origins present")
        per_origin = df.groupby("origin").size()
        if not (per_origin == 144 * 20).all():
            bad = per_origin[per_origin != 144 * 20]
            fail(f"{key}: {len(bad)} origins without full 144x20 rows, e.g. {bad.index[:3].tolist()}")
        one = df[(df["turbine"] == "Kelmarsh_01") & (df["origin"] == origins[len(origins) // 2])]
        one = one.sort_values("valid_time")
        lead = (one["valid_time"] - one["origin"]) / pd.Timedelta("1h")
        expect = np.arange(1, 145) / 6.0
        if len(one) != 144 or not np.allclose(lead.to_numpy(), expect, atol=1e-9):
            fail(f"{key}: lead/valid_time alignment broken for sampled origin")
        if not np.allclose(one["lead_hours"].to_numpy(), lead.to_numpy(), atol=1e-9):
            fail(f"{key}: lead_hours column inconsistent with origin/valid_time")
        align[key] = {"origin_min": str(origins[0]), "origin_max": str(origins[-1]),
                      "n_origins": len(origins)}
    oof_all = pd.concat([frames["power_oof1"], frames["power_oof2"], frames["power_oof3"]])
    o_min, o_max = oof_all["origin"].min(), oof_all["origin"].max()
    if not (pd.Timestamp("2023-03-01", tz="UTC") <= o_min and
            o_max < pd.Timestamp("2023-09-01", tz="UTC")):
        fail(f"OOF origins outside Mar-Aug: {o_min}..{o_max}")
    v_min, v_max = frames["val_frozen_base"]["origin"].min(), frames["val_frozen_base"]["origin"].max()
    if not (pd.Timestamp("2023-09-01", tz="UTC") <= v_min and
            v_max < pd.Timestamp("2023-11-01", tz="UTC")):
        fail(f"val origins outside Sep-Oct: {v_min}..{v_max}")
    report["checks"]["origin_alignment"] = align

    base = PowerBase.load(root)
    hand = []
    # regular point: latest hourly origin strictly before s
    pb, o, lead = base.hist_point("Kelmarsh_01", int(pd.Timestamp("2023-06-15 05:50", tz="UTC").value))
    exp_o = int(pd.Timestamp("2023-06-15 05:00", tz="UTC").value)
    if o != exp_o or abs(lead - 50 / 60) > 1e-9:
        fail(f"hist rule hand check 1 failed: origin={o}, lead={lead}")
    row = oof_all[(oof_all["turbine"] == "Kelmarsh_01") &
                  (oof_all["origin"] == pd.Timestamp("2023-06-15 05:00", tz="UTC")) &
                  (oof_all["valid_time"] == pd.Timestamp("2023-06-15 05:50", tz="UTC"))]
    if len(row) != 1 or abs(pb - float(row["p_base_kw"].iloc[0])) > 1e-9:
        fail("hist rule hand check 1: value mismatch vs raw contract row")
    hand.append({"case": "regular", "s": "2023-06-15 05:50Z", "origin": str(pd.Timestamp(o)), "lead_h": lead})
    # gap-day fallback: Apr 30 origins absent, fall back to Apr 29 23:00 (lead 13h)
    pb, o, lead = base.hist_point("Kelmarsh_01", int(pd.Timestamp("2023-04-30 12:00", tz="UTC").value))
    exp_o = int(pd.Timestamp("2023-04-29 23:00", tz="UTC").value)
    if o != exp_o or abs(lead - 13.0) > 1e-9:
        fail(f"hist rule gap fallback check failed: origin={o}, lead={lead}")
    hand.append({"case": "gap_fallback", "s": "2023-04-30 12:00Z", "origin": str(pd.Timestamp(o)), "lead_h": lead})
    # pre-March point: no coverage at all
    pb, o, lead = base.hist_point("Kelmarsh_01", int(pd.Timestamp("2023-02-28 12:00", tz="UTC").value))
    if pb is not None:
        fail("hist rule no-coverage check failed: expected None for Feb 28")
    hand.append({"case": "no_coverage", "s": "2023-02-28 12:00Z", "origin": None, "lead_h": None})
    report["checks"]["hist_rule_hand"] = hand

    scada = {}
    mism_val, mism_lab, compared = 0, 0, 0
    sample = oof_all.iloc[rng.choice(len(oof_all), size=n_scada, replace=False)]
    for turbine, tg in sample.groupby("turbine"):
        if turbine not in scada:
            scada[turbine] = load_scada_from(scada_dir, turbine)
        ns_map, pow_map, ok_map = scada[turbine]
        vt_ns = (tg["valid_time"].dt.tz_localize(None).to_numpy()
                 .astype("datetime64[ns]").astype(np.int64))
        pos = np.searchsorted(ns_map, vt_ns)
        for p, (_, r) in zip(pos, tg.iterrows()):
            if p >= len(ns_map) or ns_map[p] != r["valid_time"].value:
                mism_val += 1
                continue
            compared += 1
            if not np.isclose(pow_map[p], r["power_obs_kw"], atol=1e-9, equal_nan=True):
                mism_val += 1
            if bool(ok_map[p]) != bool(r["label_valid"]):
                mism_lab += 1
    if compared == 0 or mism_val > 0 or mism_lab > 0:
        fail(f"SCADA cross-check: compared={compared} value_mismatch={mism_val} label_mismatch={mism_lab}")
    report["checks"]["scada_cross"] = {"compared": compared, "value_mismatch": mism_val,
                                       "label_mismatch": mism_lab}
    report["verified"] = True
    return report


def load_scada_from(scada_dir, turbine):
    df = pd.read_parquet(Path(scada_dir) / f"{turbine}.parquet")
    idx = pd.DatetimeIndex(df.index if df.index.name else df.iloc[:, 0])
    order = np.argsort(idx.values)
    ns = idx.values.astype("datetime64[ns]").astype(np.int64)[order]
    power = df["power_kw"].to_numpy(dtype=np.float64)[order]
    ok = ((df["had_raw_row"] & df["scada_valid"]).to_numpy()[order] & np.isfinite(power))
    return ns, power, ok


class WindowMaker:
    """Builds history/label arrays for one block on the common origin grid."""

    SIGNAL = {"W_DIRECT": "wind", "W_NWP_ERROR": "wind", "P_BASE_RESIDUAL": "power"}

    def __init__(self, block, history_points=432, future_points=144):
        self.block = block
        self.hp = history_points
        self.fp = future_points
        self._scada = {}
        self._issue = {}
        self._runs = {}
        self._speed = {}
        self._nwp_cache = {}  # (farm, origin_ns) -> per-origin NWP bundle
        self._base_contract = None

    def scada(self, turbine):
        if turbine not in self._scada:
            self._scada[turbine] = load_scada(turbine)
        return self._scada[turbine]

    def issue(self, farm):
        if farm not in self._issue:
            self._issue[farm] = load_issue_runs(farm)
        return self._issue[farm]

    def run_inits(self, farm):
        if farm not in self._runs:
            self._runs[farm] = daily_run_inits_ns("2022-12-20", "2023-11-01")
        return self._runs[farm]

    def speed(self, farm, init_ns):
        key = (farm, int(init_ns))
        if key not in self._speed:
            self._speed[key] = nwp_speed_grid(load_run(farm, key[1]))
        return self._speed[key]

    def base_contract(self):
        """Verified base-fit power contract for P_BASE_RESIDUAL. Path comes
        from KP_BASE_CONTRACT, set only after verify_base_contract passed."""
        if self._base_contract is None:
            env = os.environ.get("KP_BASE_CONTRACT")
            if not env:
                raise BlockedError(
                    "P_BASE_RESIDUAL blocked: KP_BASE_CONTRACT not set; set it to the "
                    "base-fit run root only after verify-contract has passed")
            self._base_contract = PowerBase.load(env)
        return self._base_contract

    def _slice(self, arr, start_ns, count):
        """count consecutive 10min points starting at start_ns; None if grid gaps."""
        ns = self._cur_ns
        i = int((start_ns - ns[0]) // STEP_NS)
        if i < 0 or i + count > len(ns):
            return None
        if not (ns[i] == start_ns and ns[i + count - 1] == start_ns + (count - 1) * STEP_NS):
            return None
        return arr[i:i + count]

    def nwp_for_origin(self, farm, origin_ns):
        """Per-(farm, origin) NWP bundle, cached: future speed (144), history
        speed (432), history run init ns (432), history lead hours (432)."""
        key = (farm, int(origin_ns))
        if key in self._nwp_cache:
            return self._nwp_cache[key]
        bundle = None
        init = self.issue(farm).get(int(origin_ns))
        if init is not None:
            start_ns, vals = self.speed(farm, init)
            lo = origin_ns + STEP_NS - init
            idx0 = (lo - start_ns) // STEP_NS
            if idx0 >= 0 and idx0 + self.fp <= len(vals):
                fut = vals[idx0:idx0 + self.fp]
                hist_times = origin_ns - (self.hp - 1) * STEP_NS + np.arange(self.hp) * STEP_NS
                inits = self.run_inits(farm)
                avail_cap = origin_ns - int(RELEASE_LAG / pd.Timedelta("1ns"))
                j_cap = np.searchsorted(inits, avail_cap, side="right") - 1
                j_le = np.searchsorted(inits, hist_times, side="right") - 1
                j = np.minimum(j_le, j_cap)
                ok = (j >= 0) & (inits[np.maximum(j, 0)] >= hist_times - int(RUN_SPAN / pd.Timedelta("1ns")))
                h_speed = np.full(self.hp, np.nan)
                h_init = np.zeros(self.hp, dtype=np.int64)
                h_lead_h = np.full(self.hp, np.nan)
                for uj in np.unique(j[ok]):
                    sel = np.where(j == uj)[0]
                    i_ns = inits[uj]
                    s0, svals = self.speed(farm, i_ns)
                    lead_idx = (hist_times[sel] - i_ns - s0) // STEP_NS
                    in_range = (lead_idx >= 0) & (lead_idx < len(svals))
                    sel2, lead2 = sel[in_range], lead_idx[in_range]
                    h_speed[sel2] = svals[lead2]
                    h_init[sel2] = i_ns
                    h_lead_h[sel2] = (hist_times[sel2] - i_ns) / 3.6e12
                    ok[sel[~in_range]] = False
                if ok.all() and np.isfinite(fut).all():
                    bundle = {"future": fut, "hist": h_speed,
                              "hist_init": h_init, "hist_lead_h": h_lead_h}
        self._nwp_cache[key] = bundle
        return bundle

    def make_window(self, farm, turbine, origin):
        """Returns dict or (None, reason). History must be fully valid for the
        block signal (univariate FM input has no native missing-channel); label
        validity is carried as a mask."""
        origin_ns = int(pd.Timestamp(origin).value)
        sc = self.scada(turbine)
        self._cur_ns = sc["ns"]
        sig = self.SIGNAL[self.block]
        hist_start = origin_ns - (self.hp - 1) * STEP_NS
        fut_start = origin_ns + STEP_NS
        hist = self._slice(sc[sig], hist_start, self.hp)
        label = self._slice(sc[sig], fut_start, self.fp)
        lmask = self._slice(sc[f"{sig}_valid"], fut_start, self.fp)
        hmask = self._slice(sc[f"{sig}_valid"], hist_start, self.hp)
        if hist is None or label is None:
            return None, "times_out_of_range"
        if not hmask.all():
            return None, "history_incomplete"
        rec = {"farm": farm, "turbine": turbine, "origin": pd.Timestamp(origin),
               "hist": hist.astype(np.float64), "label": label.astype(np.float64),
               "label_mask": lmask.astype(bool)}
        if self.block == "W_DIRECT":
            rec["restore"] = np.zeros(self.fp)
        elif self.block == "W_NWP_ERROR":
            bundle = self.nwp_for_origin(farm, origin_ns)
            if bundle is None:
                return None, "nwp_missing"
            rec["hist"] = rec["hist"] - bundle["hist"]
            rec["label"] = rec["label"] - bundle["future"]
            rec["restore"] = bundle["future"]
            rec["nwp_init_future"] = pd.Timestamp(self.issue(farm)[origin_ns])
            rec["nwp_hist_init"] = bundle["hist_init"].astype("datetime64[ns]")
            rec["nwp_hist_lead_h"] = bundle["hist_lead_h"]
        elif self.block == "P_BASE_RESIDUAL":
            bundle = self.base_contract().window_bundle(turbine, origin_ns, self.hp, self.fp)
            if bundle is None:
                return None, "base_missing"
            rec["hist"] = rec["hist"] - bundle["hist"]
            rec["label"] = rec["label"] - bundle["future"]
            rec["restore"] = bundle["future"]
            rec["base_hist_origin"] = bundle["hist_origin"].astype("datetime64[ns]")
            rec["base_hist_lead_h"] = bundle["hist_lead_h"]
        return rec, None


def origin_grid(split, cfg):
    lo, hi = cfg["train_origins"] if split == "train" else cfg["val_origins"]
    start = pd.Timestamp(lo, tz="UTC")
    # last origin whose full 24h label window ends strictly before the split
    # end (same boundary rule as the base-fit partitions): origin <= hi - 25h
    stop = pd.Timestamp(hi, tz="UTC") - pd.Timedelta(hours=25)
    return pd.date_range(start, stop, freq="1h")


MANIFEST_PARQUET = "common_origins.parquet"
MANIFEST_META = "manifest_meta.json"
MANIFEST_VERIFIED = "manifest_verified.json"


def manifest_fingerprint(cfg, blocks):
    """What a manifest depends on: window geometry, split boundaries, the
    block set, and the data.py logic that decided usability. Any code or
    config change invalidates a previously built/verified manifest."""
    return {"blocks": sorted(blocks),
            "history_points": cfg["history_points"],
            "future_points": cfg["future_points"],
            "train_origins": list(cfg["train_origins"]),
            "val_origins": list(cfg["val_origins"]),
            "data_py_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest()}


def build_manifest(cfg, out_path, blocks=("W_DIRECT", "W_NWP_ERROR")):
    """Common origin manifest, one row per (split, block, farm, turbine,
    origin) with usability and drop reason. Also writes manifest_meta.json
    with the fingerprint verify_manifest and the watcher gate check."""
    rows = []
    makers = {b: WindowMaker(b, cfg["history_points"], cfg["future_points"]) for b in blocks}
    for split in ("train", "val"):
        origins = origin_grid(split, cfg)
        for farm, turbine in list_turbines():
            for block, maker in makers.items():
                for origin in origins:
                    rec, reason = maker.make_window(farm, turbine, origin)
                    rows.append({"split": split, "block": block, "farm": farm,
                                 "turbine": turbine, "origin": origin,
                                 "usable": rec is not None, "drop_reason": reason})
    df = pd.DataFrame(rows)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(out_path)
    summary = (df.groupby(["split", "block", "usable"]).size().unstack(fill_value=0)
               .rename(columns={True: "usable", False: "dropped"}))
    meta = {"fingerprint": manifest_fingerprint(cfg, blocks),
            "created_utc": pd.Timestamp.utcnow().isoformat(),
            "n_rows": int(len(df)),
            "counts": {f"{split}|{block}": {"usable": int(g["usable"].sum()),
                                             "total": int(len(g))}
                       for (split, block), g in df.groupby(["split", "block"])}}
    (out_path.parent / MANIFEST_META).write_text(json.dumps(meta, indent=1))
    return df, summary


def _common_keys_from(df, split):
    piv = (df[df["split"] == split]
           .pivot_table(index=["farm", "turbine", "origin"], columns="block",
                        values="usable", aggfunc="first"))
    if piv.isna().any().any():
        raise BlockedError("manifest rows are not covered by every block; rebuild it")
    common = piv.index[piv.all(axis=1)]
    return sorted((f, t, pd.Timestamp(o)) for f, t, o in common)


def load_common_keys(run_dir, cfg, split):
    """(farm, turbine, origin) keys usable in EVERY block of the common
    manifest. Training and validation both draw from this intersection only
    (三块共同训练起报); nothing outside it may be trained or scored."""
    path = Path(run_dir) / "manifest" / MANIFEST_PARQUET
    if not path.exists():
        raise BlockedError(
            f"common manifest missing at {path}; run `manifest --blocks all` "
            "and `verify-manifest` before any training or scoring")
    df = pd.read_parquet(path, columns=["split", "block", "farm", "turbine",
                                        "origin", "usable"])
    return _common_keys_from(df, split)


def verify_manifest(run_dir, cfg, require_blocks, val_subset_n=256,
                    n_spot_train=16, n_spot_val=8, seed=42):
    """Hard gate before ANY dispatch. The common manifest must exist, match
    the current code/config fingerprint, cover every required block on both
    splits with exactly the cfg origin grid, leave a common intersection large
    enough for the protocol (train >= one effective batch, val >= the fixed
    selection subset), and spot-checked usable windows must still build under
    the current code. Writes manifest/manifest_verified.json; raises
    BlockedError on any failed check."""
    mdir = Path(run_dir) / "manifest"
    report = {"run_dir": str(run_dir), "checks": {}}

    def fail(msg):
        raise BlockedError(f"manifest verification failed: {msg}")

    path = mdir / MANIFEST_PARQUET
    meta_path = mdir / MANIFEST_META
    if not path.exists():
        fail(f"manifest parquet missing at {path}")
    if not meta_path.exists():
        fail(f"manifest meta missing at {meta_path}; rebuild with `manifest --blocks all`")
    meta = json.loads(meta_path.read_text())
    expect_fp = manifest_fingerprint(cfg, require_blocks)
    if meta.get("fingerprint") != expect_fp:
        fail("fingerprint mismatch (code or config changed since build); "
             "rebuild with `manifest --blocks all`")
    report["checks"]["fingerprint"] = "match"

    df = pd.read_parquet(path)
    if set(df["block"].unique()) != set(require_blocks):
        fail(f"manifest blocks {sorted(df['block'].unique())} != required {sorted(require_blocks)}")
    if set(df["split"].unique()) != {"train", "val"}:
        fail(f"manifest splits {sorted(df['split'].unique())} != ['train', 'val']")
    n_turbines = len(list_turbines())
    for split in ("train", "val"):
        grid = set(origin_grid(split, cfg))
        seen = set(pd.DatetimeIndex(df[df["split"] == split]["origin"].unique()))
        if seen != grid:
            fail(f"{split}: manifest origins do not equal the current origin grid")
        per_block = df[df["split"] == split].groupby("block").size()
        if not (per_block == n_turbines * len(grid)).all():
            fail(f"{split}: row counts per block incomplete: {per_block.to_dict()}")
    report["checks"]["coverage"] = "all blocks x splits x full origin grid"

    common_counts, spot = {}, []
    rng = np.random.default_rng(seed)
    for split, n_spot in (("train", n_spot_train), ("val", n_spot_val)):
        keys = _common_keys_from(df, split)
        common_counts[split] = len(keys)
        if split == "train" and len(keys) < cfg["effective_batch"]:
            fail(f"train common intersection {len(keys)} < effective batch {cfg['effective_batch']}")
        if split == "val" and len(keys) < val_subset_n:
            fail(f"val common intersection {len(keys)} < val subset size {val_subset_n}")
        take = min(n_spot, len(keys))
        idx = rng.choice(len(keys), size=take, replace=False)
        makers = {b: WindowMaker(b, cfg["history_points"], cfg["future_points"])
                  for b in require_blocks}
        for i in idx:
            farm, turbine, origin = keys[int(i)]
            for block, maker in makers.items():
                rec, reason = maker.make_window(farm, turbine, origin)
                if rec is None:
                    fail(f"spot check: {split} {farm}/{turbine}/{origin} marked "
                         f"common-usable but {block} window fails: {reason}")
            spot.append({"split": split, "farm": farm, "turbine": turbine,
                         "origin": str(origin), "ok": True})
    report["checks"]["common_usable"] = common_counts
    report["checks"]["min_required"] = {"train": cfg["effective_batch"], "val": val_subset_n}
    report["checks"]["spot_checked_windows"] = len(spot)
    report["verified"] = True
    report["fingerprint"] = expect_fp
    report["verified_utc"] = pd.Timestamp.utcnow().isoformat()
    (mdir / MANIFEST_VERIFIED).write_text(json.dumps(report, indent=1, default=str))
    return report

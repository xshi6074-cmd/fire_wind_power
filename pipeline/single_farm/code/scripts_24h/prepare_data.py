"""prepare_data.py v3 - build this batch's caches from repo-described inputs.

Inputs
  --scada-in   dir of per-turbine parquet/csv (repo cleaning output or raw
               export) with EXPLICIT columns (no fuzzy matching):
                 timestamp_utc (or timestamp), turbine_id, wind_speed_ms,
                 power_kw, optional p_clean_kw (repo cleaned power),
                 optional available, optional temperature_c/pressure_pa.
               Bare numeric turbine ids without a farm prefix are REJECTED
               (ambiguous between farms). wind_direction_deg is never
               treated as wind speed.
  --gefs-in    parquet with farm, init_time, lead_time, ensemble_member,
               wind_u_80m, wind_v_80m [, temperature_80m, pressure_80m].
Outputs ($KP_DATA_ROOT)
  scada_keepfirst/<Turbine>.parquet
      timestamp index (UTC, 10-min, keep-first); wind_speed_ms, power_kw
      (ORIGINAL pre-cleaning values; p_clean_kw never substituted),
      wind_speed_ms_orig/power_kw_orig (identical copies for the
      cleaning=original mask rebuild), row_source (file provenance),
      had_raw_row, scada_valid = had_raw_row & source availability ONLY
      (physical range violations go to range_flag, they do NOT delete
      valid wind rows), range_flag, optional temperature_c/pressure_pa.
  gefs/<Farm>/<YYYYMMDD>.parquet  lead_time, ensemble_member, wind_u_80m,
      wind_v_80m (+temperature_80m/pressure_80m when provided - required
      for October-structure cells; preflight refuses those cells if absent)
  gefs/<Farm>_issue_runs.parquet
      SEMANTICS (matches fm_finetune.data.load_issue_runs): one row per
      legal 10-min forecast ORIGIN: issue_time = origin, init_time = the
      freshest run with init + 7h <= origin (the protocol availability
      rule, applied HERE once). This is NOT a publication-time table; raw
      publication metadata, when supplied, is stored separately in
      gefs/<Farm>_run_publication.parquet.
If the SCADA input is already cleaned (p_clean_kw present) and original
power/wind columns are missing, the converter REFUSES: the
cleaning=original control cannot be faked from cleaned data.
"""
import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd

RATED = 2050.0
FARMS = {"Kelmarsh": [f"Kelmarsh_{i:02d}" for i in range(1, 7)],
         "Penmanshiel": [f"Penmanshiel_{i:02d}" for i in range(1, 16)
                         if i != 3]}
ID_MAP = {}
for _farm, _tids in FARMS.items():
    for _t in _tids:
        _n = int(_t.rsplit("_", 1)[1])
        ID_MAP[_t] = _t
        ID_MAP[f"KWF{_n}" if _farm == "Kelmarsh" else f"T{_n:02d}"] = _t
COLS = {"timestamp": ("timestamp_utc", "timestamp"),
        "turbine": ("turbine_id", "turbine"),
        "wind": ("wind_speed_ms",),
        "power": ("power_kw",),
        "p_clean": ("p_clean_kw",),
        "available": ("available", "data_availability"),
        "temp": ("temperature_c", "temperature"),
        "pressure": ("pressure_pa", "pressure")}


def _pick(df, key, required=True, fname=""):
    for c in COLS[key]:
        if c in df.columns:
            return c
    if required:
        sys.exit(f"{fname}: required column for '{key}' not found; expected "
                 f"one of {COLS[key]}, got {list(df.columns)}")
    return None


def convert_scada(scada_in, out_dir, report):
    out_dir.mkdir(parents=True, exist_ok=True)
    files = sorted(Path(scada_in).glob("*.parquet")) + \
        sorted(Path(scada_in).glob("*.csv"))
    if not files:
        sys.exit(f"no parquet/csv under {scada_in}; for Greenbyte zips use "
                 "pipeline/source_transfer/code/src/block1/cleaning.py::read_zip / "
                 "load_site_year (main @ eb39457, lines 116/152) to export "
                 "per-turbine parquet first")
    frames = []
    for f in files:
        df = pd.read_parquet(f) if f.suffix == ".parquet" else pd.read_csv(f)
        tc = _pick(df, "timestamp", fname=f.name) if "timestamp_utc" in \
            df.columns or "timestamp" in df.columns else None
        if tc is None and df.index.name in COLS["timestamp"]:
            t = pd.to_datetime(df.index, utc=True)
        elif tc:
            t = pd.to_datetime(df[tc], utc=True)
        else:
            sys.exit(f"{f.name}: no timestamp_utc/timestamp column or index")
        tidc = _pick(df, "turbine", fname=f.name)
        wc = _pick(df, "wind", fname=f.name)
        pc = _pick(df, "power", fname=f.name)
        raw_ids = df[tidc].astype(str).str.strip()
        bad = [x for x in raw_ids.unique()
               if x not in ID_MAP and not any(ch.isalpha() for ch in x)]
        if bad:
            sys.exit(f"{f.name}: ambiguous bare-numeric turbine ids {bad} "
                     "without farm prefix - refusing (Kelmarsh vs "
                     "Penmanshiel cannot be guessed)")
        unmapped = [x for x in raw_ids.unique() if x not in ID_MAP]
        if unmapped:
            sys.exit(f"{f.name}: unmapped turbine ids {unmapped}; known: "
                     f"{sorted(ID_MAP)[:6]}...")
        av = _pick(df, "available", required=False)
        fr = pd.DataFrame({
            "turbine_id": raw_ids.map(ID_MAP), "timestamp": t,
            "wind_speed_ms": pd.to_numeric(df[wc], errors="coerce"),
            "power_kw": pd.to_numeric(df[pc], errors="coerce"),
            "available": df[av].astype(bool) if av else True,
            "row_source": f.name})
        if _pick(df, "temp", required=False):
            fr["temperature_c"] = pd.to_numeric(df[_pick(df, "temp")],
                                                errors="coerce")
        if _pick(df, "pressure", required=False):
            fr["pressure_pa"] = pd.to_numeric(df[_pick(df, "pressure")],
                                              errors="coerce")
        frames.append(fr)
    alldf = pd.concat(frames, ignore_index=True)
    alldf = alldf.sort_values(["turbine_id", "timestamp"])
    alldf = alldf.drop_duplicates(["turbine_id", "timestamp"], keep="first")
    for tid, g in alldf.groupby("turbine_id"):
        grid = pd.date_range(g.timestamp.min().floor("10min"),
                             g.timestamp.max().ceil("10min"), freq="10min",
                             tz="UTC")
        s = g.set_index("timestamp").reindex(grid)
        out = pd.DataFrame({
            "wind_speed_ms": s.wind_speed_ms.astype("float64"),
            "power_kw": s.power_kw.astype("float64"),
            "wind_speed_ms_orig": s.wind_speed_ms.astype("float64"),
            "power_kw_orig": s.power_kw.astype("float64"),
            "row_source": s.row_source.fillna("").astype(str),
            "had_raw_row": s.turbine_id.notna()})
        out["scada_valid"] = out.had_raw_row & \
            s.available.fillna(False).astype(bool)
        out["range_flag"] = ((out.wind_speed_ms.abs() > 60)
                             | (out.power_kw.abs() > 1.5 * RATED)).fillna(False)
        for extra in ("temperature_c", "pressure_pa"):
            if extra in s.columns:
                out[extra] = s[extra].astype("float64")
        out.index.name = "timestamp"
        out.to_parquet(out_dir / f"{tid}.parquet")
        report["scada"][tid] = {"rows": int(len(out)),
                                "coverage_raw": float(out.had_raw_row.mean()),
                                "valid": float(out.scada_valid.mean()),
                                "range_flagged": int(out.range_flag.sum()),
                                "begin": str(grid[0]), "end": str(grid[-1]),
                                "source_files": sorted(set(g.row_source))}


def convert_gefs(gefs_in, out_dir, report):
    out_dir.mkdir(parents=True, exist_ok=True)
    df = pd.read_parquet(gefs_in) if Path(gefs_in).is_file() else \
        pd.concat([pd.read_parquet(f)
                   for f in sorted(Path(gefs_in).glob("*.parquet"))])
    need = ["farm", "init_time", "lead_time", "ensemble_member",
            "wind_u_80m", "wind_v_80m"]
    miss = [c for c in need if c not in df.columns]
    if miss:
        sys.exit(f"gefs input missing {miss}; expected columns {need} "
                 "(see parts/cold_start coldstart_gefs.py outputs)")
    has_pub = "publication_time" in df.columns
    for farm, g in df.groupby("farm"):
        farm_dir = out_dir / str(farm)
        farm_dir.mkdir(exist_ok=True)
        g = g.assign(_init=pd.to_datetime(g.init_time, utc=True))
        # 00Z single-run-per-day convention (matches fm_finetune.data
        # load_run, which reads by DATE only). Multi-init days would be
        # silently averaged by the loader's pivot - REFUSE instead.
        hours = set(g._init.dt.hour.unique())
        if hours != {0}:
            sys.exit(f"{farm}: non-00Z init hours {sorted(hours)}; only the "
                     "00Z daily-run convention is supported (loader reads "
                     "by date). Multi-cycle support would require loader/"
                     "cache-key changes - out of scope, provide 00Z runs")
        per_day = g.groupby(g._init.dt.strftime("%Y%m%d"))._init.nunique()
        multi = per_day[per_day > 1]
        if len(multi):
            sys.exit(f"{farm}: multiple inits on days "
                     f"{list(multi.index)[:3]} - refusing to mix batches "
                     "into one daily file")
        for day, dg in g.groupby(g._init.dt.strftime("%Y%m%d")):
            out = pd.DataFrame({
                "init_time": dg._init,  # kept: real init identity per file
                "lead_time": pd.to_timedelta(dg.lead_time),
                "ensemble_member": dg.ensemble_member.astype(int),
                "wind_u_80m": dg.wind_u_80m.astype(float),
                "wind_v_80m": dg.wind_v_80m.astype(float)})
            for extra in ("temperature_80m", "pressure_80m"):
                if extra in dg.columns:
                    out[extra] = dg[extra].astype(float)
            out.to_parquet(farm_dir / f"{day}.parquet")
        inits = np.sort(g._init.unique())
        # origin -> freshest init with init + 7h <= origin (protocol rule)
        first_origin = pd.Timestamp(inits[0]) + pd.Timedelta(hours=7)
        last_origin = pd.Timestamp(inits[-1]) + pd.Timedelta(hours=72)
        origins = pd.date_range(first_origin.ceil("10min"), last_origin,
                                freq="10min", tz="UTC")
        init_ns = inits.astype("datetime64[ns]").astype(np.int64)
        cut = (origins.values.astype("datetime64[ns]").astype(np.int64)
               - int(pd.Timedelta(hours=7).value))
        j = np.searchsorted(init_ns, cut, side="right") - 1
        keep = j >= 0
        ir = pd.DataFrame({
            "issue_time": origins[keep],
            "init_time": pd.to_datetime(init_ns[j[keep]])})
        ir.to_parquet(out_dir / f"{farm}_issue_runs.parquet", index=False)
        if has_pub:
            pub = g.groupby("_init").publication_time.first().reset_index()
            pub.to_parquet(out_dir / f"{farm}_run_publication.parquet",
                           index=False)
        report["gefs"][str(farm)] = {
            "days": int(len(set(pd.to_datetime(inits).strftime("%Y%m%d")))),
            "origins_mapped": int(keep.sum()),
            "rule": "origin -> freshest init with init+7h<=origin "
                    "(single application of the protocol rule)",
            "publication_metadata": "stored separately" if has_pub
            else "not provided"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scada-in", required=True)
    ap.add_argument("--gefs-in", required=True)
    ap.add_argument("--data-root", default=None)
    args = ap.parse_args()
    root = Path(args.data_root or os.environ.get("KP_DATA_ROOT", ""))
    if not str(root):
        sys.exit("set --data-root or KP_DATA_ROOT")
    report = {"scada": {}, "gefs": {},
              "issue_runs_semantics": "origin -> selected init "
                                      "(init+7h<=origin), NOT publication "
                                      "times; loader applies no extra shift"}
    convert_scada(args.scada_in, root / "scada_keepfirst", report)
    convert_gefs(args.gefs_in, root / "gefs", report)
    (root / "prepare_report.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()

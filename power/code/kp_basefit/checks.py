"""Key checks for the base-fit stage. Writes evidence_checks.json.

Covers: NWP availability <= origin; label windows never cross partition
boundaries; OOF fit labels strictly before predicted blocks; base+residual
exact reconstruction; zero vs missing labels; model save/reload consistency;
a small hand-computed mask/units/per-turbine aggregation example scored
through the authoritative entry; consistency between the two independently
produced validation base-prediction artifacts.
"""
from __future__ import annotations

import json
import time

import numpy as np
import pandas as pd

from .common import FARMS, data_root, load_config, load_statics, md5_of, stage_dir
from .score import compute_all


def check_features(cfg: dict) -> dict:
    out = {}
    bounds = {k: (pd.Timestamp(a, tz="UTC"), pd.Timestamp(b, tz="UTC"))
              for k, (a, b) in cfg["partitions"].items()}
    for farm in FARMS:
        feat = pd.read_parquet(stage_dir(cfg, "features") / f"{farm}.parquet")
        rec = {
            "rows": int(len(feat)),
            "availability_ok": bool((feat.nwp_available_time <= feat.origin).all()),
            "lead_range_ok": bool(((feat.lead_hours > 0)
                                   & (feat.lead_hours <= cfg["horizon_hours"])).all()),
            "feature_nan_rows": int(feat[["nwp_ws_mean", "nwp_ws_std", "nwp_u_mean",
                                          "nwp_v_mean", "nwp_temp_c",
                                          "nwp_pres_pa"]].isna().any(axis=1).sum()),
        }
        for part, (lo, hi) in bounds.items():
            sub = feat.loc[feat.partition == part]
            if len(sub):
                rec[f"{part}_window_ok"] = bool((sub.valid_time >= lo).all()
                                                and (sub.valid_time < hi).all())
        out[farm] = rec
    return out


def check_oof_and_reconstruction(cfg: dict) -> dict:
    out = {}
    bounds = {k: (pd.Timestamp(a, tz="UTC"), pd.Timestamp(b, tz="UTC"))
              for k, (a, b) in cfg["partitions"].items()}
    for path in sorted(stage_dir(cfg, "oof").glob("power_*.parquet")):
        name = path.stem
        frame = pd.read_parquet(path)
        sample = frame.dropna(subset=["power_obs_kw"]).sample(
            n=min(100000, frame.label_valid.sum()), random_state=cfg["seed"])
        recon = (sample.r_p_kw + sample.p_base_kw - sample.power_obs_kw).abs().max()
        out[name] = {
            "rows": int(len(frame)),
            "reconstruction_max_abs_kw": float(recon),
            "reconstruction_exact": bool(recon == 0.0),
            "reconstruction_ok_1e-9": bool(recon < 1e-9),
            "label_nan_rows": int((~frame.label_valid).sum()),
            "power_zero_labels": int((frame.power_obs_kw == 0).sum()),
            "power_negative_labels": int((frame.power_obs_kw < 0).sum()),
        }
    for part in ("train", "val"):
        frame = pd.read_parquet(stage_dir(cfg, "contract") / f"wind_{part}.parquet")
        sample = frame.dropna(subset=["wind_obs_ms"]).sample(
            n=min(100000, frame.label_valid.sum()), random_state=cfg["seed"])
        recon = (sample.r_w_ms + sample.b_w_ms - sample.wind_obs_ms).abs().max()
        lo, hi = bounds[part]
        out[f"wind_{part}"] = {
            "rows": int(len(frame)),
            "reconstruction_max_abs_ms": float(recon),
            "reconstruction_exact": bool(recon == 0.0),
            "reconstruction_ok_1e-12": bool(recon < 1e-12),
            "window_ok": bool((frame.valid_time >= lo).all()
                              and (frame.valid_time < hi).all()),
            "wind_zero_labels": int((frame.wind_obs_ms == 0).sum()),
        }
    return out


def check_fit_boundaries(cfg: dict) -> dict:
    with open(stage_dir(cfg, "models") / "manifest.json", encoding="utf-8") as fh:
        manifest = json.load(fh)
    out = {}
    for seg in manifest["segments"]:
        fit_hi = pd.Timestamp(seg["fit_range"][1], tz="UTC")
        pred_lo = pd.Timestamp(seg["predict_range"][0], tz="UTC")
        out[seg["name"]] = {"fit_before_predict": bool(fit_hi <= pred_lo),
                            "reload_ok": seg["model"]["ok"],
                            "reload_max_abs_diff_kw": seg["model"]["reload_max_abs_diff_kw"]}
    return out


def check_val_prediction_consistency(cfg: dict) -> dict:
    a = pd.read_parquet(stage_dir(cfg, "pred") / "power_val.parquet",
                        columns=["farm", "turbine", "origin", "valid_time", "p_base_kw"])
    b = pd.read_parquet(stage_dir(cfg, "pred") / "val_predictions.parquet",
                        columns=["target", "method", "farm", "turbine", "origin",
                                 "valid_time", "pred"])
    b = b.loc[(b.target == "power") & (b.method == "base_catboost")]
    merged = a.merge(b, on=["farm", "turbine", "origin", "valid_time"], validate="1:1")
    diff = (merged.p_base_kw - merged.pred).abs().max()
    return {"rows_compared": int(len(merged)),
            "max_abs_diff_kw": float(diff), "consistent": bool(diff < 1e-6)}


def check_hand_aggregation(cfg: dict) -> dict:
    """Small synthetic example computed independently (plain Python math) and
    through the authoritative scorer; both must agree exactly."""
    rng_rows = []
    # turbine A rated 2000: preds/obs pairs with errors 2, -4, 0 (zero label kept)
    for i, (p, o) in enumerate([(12.0, 10.0), (6.0, 10.0), (0.0, 0.0)]):
        rng_rows.append(("power", "m1", "F", "A", i + 1, p, o, 2000.0))
    # turbine A: one row with missing label (excluded), one with missing pred
    rng_rows.append(("power", "m1", "F", "A", 4, 5.0, np.nan, 2000.0))
    rng_rows.append(("power", "m1", "F", "A", 5, np.nan, 7.0, 2000.0))
    # turbine B rated 1000: errors 1, 3
    for i, (p, o) in enumerate([(3.0, 2.0), (7.0, 4.0)]):
        rng_rows.append(("power", "m1", "F", "B", i + 1, p, o, 1000.0))
    # second method identical on the valid cells so common mask == own mask
    frame = pd.DataFrame(rng_rows, columns=["target", "method", "farm", "turbine",
                                            "seq", "pred", "obs", "rated_power_kw"])
    frame["origin"] = pd.Timestamp("2023-09-01", tz="UTC")
    frame["valid_time"] = frame.origin + pd.to_timedelta(frame.seq * 10, unit="min")
    frame["lead_hours"] = frame.seq / 6.0
    frame["label_valid"] = frame.obs.notna()
    m2 = frame.loc[frame.label_valid & frame.pred.notna()].copy()
    m2["method"] = "m2"
    frame = pd.concat([frame, m2], ignore_index=True)
    # manual expectation, method m1, mask own: turbine A errors 2,-4,0 -> n=3
    rmse_a = float(np.sqrt((4 + 16 + 0) / 3))
    mae_a = (2 + 4 + 0) / 3
    rmse_b = float(np.sqrt((1 + 9) / 2))
    mae_b = (1 + 3) / 2
    expected = {
        "A": {"n": 3, "rmse": rmse_a, "mae": mae_a, "nrmse": rmse_a / 2000.0},
        "B": {"n": 2, "rmse": rmse_b, "mae": mae_b, "nrmse": rmse_b / 1000.0},
    }
    _, turbine_table, farm_table = compute_all(cfg, frame)
    got = turbine_table.loc[(turbine_table.target == "power")
                            & (turbine_table.method == "m1")
                            & (turbine_table["mask"] == "own_mask")
                            & (turbine_table.lead_bin == "all")]
    ok = True
    for rec in got.itertuples():
        exp = expected[rec.turbine]
        ok &= (rec.n == exp["n"] and abs(rec.rmse - exp["rmse"]) < 1e-12
               and abs(rec.mae - exp["mae"]) < 1e-12
               and abs(rec.nrmse - exp["nrmse"]) < 1e-15)
    farm_row = farm_table.loc[(farm_table.method == "m1")
                              & (farm_table["mask"] == "own_mask")
                              & (farm_table.lead_bin == "all")].iloc[0]
    ok &= abs(farm_row.rmse - (rmse_a + rmse_b) / 2) < 1e-12
    ok &= abs(farm_row.nrmse - (rmse_a / 2000.0 + rmse_b / 1000.0) / 2) < 1e-15
    ok &= int(farm_row.n_turbines) == 2
    # common mask: m1's NaN-pred cell (A, seq5) excluded from m2 as well
    common = turbine_table.loc[(turbine_table.method == "m2")
                               & (turbine_table["mask"] == "common_mask")
                               & (turbine_table.lead_bin == "all")]
    ok &= int(common.loc[common.turbine == "A", "n"].iloc[0]) == 3
    return {"hand_example_ok": bool(ok),
            "expected_turbine_A_n": 3, "farm_rmse": float(farm_row.rmse)}


def data_fingerprints(cfg: dict) -> dict:
    root = data_root(cfg)
    out = {"scada_keepfirst": {}, "gefs_issue_runs": {}, "statics": {}, "meta": {}}
    for path in sorted((root / "scada_keepfirst").glob("*.parquet")):
        out["scada_keepfirst"][path.name] = md5_of(path)
    for farm in FARMS:
        out["gefs_issue_runs"][farm] = md5_of(root / "gefs" / f"{farm}_issue_runs.parquet")
        out["statics"][farm] = md5_of(root / "raw" / farm / f"{farm}_WT_static.csv")
    out["meta"]["rebuild_meta.json"] = md5_of(root / "scada_keepfirst" / "rebuild_meta.json")
    out["gefs_day_files"] = "per-file md5 in nwp_stats/*_qa.json"
    return out


def main(config_path: str | None = None) -> dict:
    cfg = load_config(config_path)
    started = time.time()
    evidence = {
        "features": check_features(cfg),
        "oof_and_reconstruction": check_oof_and_reconstruction(cfg),
        "fit_boundaries": check_fit_boundaries(cfg),
        "val_prediction_consistency": check_val_prediction_consistency(cfg),
        "hand_aggregation": check_hand_aggregation(cfg),
        "data_fingerprints": data_fingerprints(cfg),
        "wall_seconds": None,
    }
    evidence["wall_seconds"] = round(time.time() - started, 2)
    with open(stage_dir(cfg, "evidence") / "evidence_checks.json", "w", encoding="utf-8") as fh:
        json.dump(evidence, fh, indent=1, default=str)
    return evidence


if __name__ == "__main__":
    import sys
    main(sys.argv[1] if len(sys.argv) > 1 else None)

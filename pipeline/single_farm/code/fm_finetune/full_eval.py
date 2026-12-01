"""Full Sep-Oct common-validation evaluation: per-point export + scoring.

Covers the twelve trained adapters and the two frozen bases per block on the
manifest common val intersection. One code path for both target kinds:
- builds (or loads a cached) block window set (hist/label/mask/restore) in
  sorted manifest order; membership comes only from load_common_keys,
- predicts with the frozen base or a fresh base + saved best_adapter,
- restores residual-space predictions for W_NWP_ERROR / P_BASE_RESIDUAL by
  adding back the same NWP speed / power base used to build the labels,
- exports a per-point parquet (farm, turbine, origin, valid_time, lead,
  residual-scale pred/label, restore, restored-scale pred/label, mask) plus
  an identity metadata json (adapter md5, code/module hashes, model revision,
  manifest fingerprint, window/failure denominators, throughput),
- scores with evaluate.score on the restored scale; for residual blocks also
  scores the residual scale and records the per-turbine RMSE/MAE equality
  check (same window, same valid label, same restore => the differences are
  numerically identical by construction; verified here, not assumed).

Window caches are per block and reused across the six targets of that block
(2 bases x {frozen, attn_qkvo, out_proj}); they contain only data, never
predictions, so reuse cannot leak predictions between targets.
"""

import hashlib
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from . import configs as C
from .data import WindowMaker, load_common_keys
from .evaluate import score
from .models import load_base_model, predict_windows, resolve_targets
from .train import make_batches

EVAL_DIR = "full_eval"
STEP = pd.Timedelta("10min")


def eval_root(run_dir):
    return Path(run_dir) / EVAL_DIR


def parse_target(target):
    """'frozen__<block>__<base>' or one of the twelve config ids."""
    if target.startswith("frozen__"):
        _, block, base = target.split("__")
        if block not in C.BLOCKS or base not in C.BASES:
            raise ValueError(f"bad frozen target {target}")
        return {"kind": "frozen", "block": block, "base": base, "arm": None,
                "target": target}
    c = next((c for c in C.CONFIGS if c["config_id"] == target), None)
    if c is None:
        raise ValueError(f"unknown target {target}")
    return {"kind": "adapter", "block": c["block"], "base": c["base"],
            "arm": c["arm"], "target": target}


def all_targets():
    out = [f"frozen__{b}__{base}" for b in C.BLOCKS for base in C.BASES]
    out += [c["config_id"] for c in C.CONFIGS]
    return out


def build_block_windows(block, cfg, run_dir):
    """All common-val windows for one block in sorted manifest order.
    Returns (records, build_failures, keys). Build failures should not occur
    after verify_manifest, but are kept in the denominator if they do."""
    keys = load_common_keys(run_dir, cfg, "val")
    maker = WindowMaker(block, cfg["history_points"], cfg["future_points"])
    records, failures = [], []
    for farm, turbine, origin in keys:
        rec, reason = maker.make_window(farm, turbine, origin)
        if rec is None:
            failures.append({"farm": farm, "turbine": turbine,
                             "origin": str(origin), "reason": reason})
        else:
            records.append(rec)
    return records, failures, keys


def cache_windows(block, cfg, run_dir):
    """Build and cache block windows (data only, no predictions)."""
    out = eval_root(run_dir) / "windows" / f"{block}.npz"
    out.parent.mkdir(parents=True, exist_ok=True)
    records, failures, keys = build_block_windows(block, cfg, run_dir)
    np.savez_compressed(
        out,
        hist=np.stack([r["hist"] for r in records]),
        label=np.stack([r["label"] for r in records]),
        label_mask=np.stack([r["label_mask"] for r in records]),
        restore=np.stack([r["restore"] for r in records]),
        keys=np.array([[r["farm"], r["turbine"], str(r["origin"])] for r in records]),
    )
    fail_path = out.with_suffix(".build_failures.json")
    fail_path.write_text(json.dumps({"n_keys": len(keys), "built": len(records),
                                     "build_failures": failures}, indent=1))
    return {"cache": str(out), "n_keys": len(keys), "built": len(records),
            "build_failures": len(failures)}


def load_windows(block, cfg, run_dir):
    path = eval_root(run_dir) / "windows" / f"{block}.npz"
    if not path.exists():
        cache_windows(block, cfg, run_dir)
    # NpzFile decodes a whole array on each access. Read each array once so
    # rows can share their storage instead of keeping one copy per window.
    with np.load(path, allow_pickle=False) as z:
        keys = z["keys"]
        fields = {name: z[name] for name in ("hist", "label", "label_mask", "restore")}
    records = []
    for i, key in enumerate(keys):
        farm, turbine, origin = (str(x) for x in key)
        records.append({"farm": farm, "turbine": turbine,
                        "origin": pd.Timestamp(origin),
                        **{name: values[i] for name, values in fields.items()}})
    fail_path = path.with_suffix(".build_failures.json")
    n_keys = len(records)
    build_failures = []
    if fail_path.exists():
        meta = json.loads(fail_path.read_text())
        n_keys = meta["n_keys"]
        build_failures = meta["build_failures"]
    return records, build_failures, n_keys


def _file_md5(path):
    h = hashlib.md5()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def _identity(run_dir, spec, adapter_dir):
    import fm_finetune
    code_dir = Path(fm_finetune.__file__).resolve().parent
    ident = {
        "target": spec["target"], "kind": spec["kind"], "block": spec["block"],
        "base": spec["base"], "arm": spec["arm"],
        "model": {k: C.MODELS[spec["base"]][k] for k in
                  ("repo_id", "revision", "point_output")},
        "module_sha256": {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                          for p in sorted(code_dir.glob("*.py"))},
        "point_head_meaning": C.MODELS[spec["base"]]["point_output"],
        "eval_horizon": C.MODELS[spec["base"]]["eval_horizon"],
    }
    git_head = os.environ.get("KP_GIT_HEAD")
    if git_head:
        ident["git_head"] = git_head
    manifest_meta = Path(run_dir) / "manifest" / "manifest_meta.json"
    if manifest_meta.exists():
        ident["manifest_fingerprint"] = json.loads(
            manifest_meta.read_text()).get("fingerprint")
    if adapter_dir is not None:
        weights = Path(adapter_dir) / "adapter_model.safetensors"
        ident["adapter_dir"] = str(adapter_dir)
        ident["adapter_md5"] = _file_md5(weights)
        ident["adapter_config_md5"] = _file_md5(Path(adapter_dir) / "adapter_config.json")
    return ident


def run_eval(target, run_dir, device="cuda", limit=None, batch_size=16,
             per_farm_limit=None):
    """Predict + export + score one target on the full common val set."""
    t0 = time.time()
    spec = parse_target(target)
    root = eval_root(run_dir)
    (root / "points").mkdir(parents=True, exist_ok=True)
    (root / "scores").mkdir(parents=True, exist_ok=True)
    (root / "meta").mkdir(parents=True, exist_ok=True)

    records, build_failures, n_keys = load_windows(spec["block"], C.SHARED, run_dir)
    if per_farm_limit:
        counts, sel = {}, []
        for r in records:
            if counts.get(r["farm"], 0) < per_farm_limit:
                sel.append(r)
                counts[r["farm"]] = counts.get(r["farm"], 0) + 1
        records = sel
    elif limit:
        records = records[:limit]

    adapter_dir = None
    model = load_base_model(spec["base"], C.MODELS[spec["base"]]["snapshot"],
                            device=device)
    if spec["kind"] == "adapter":
        adapter_dir = Path(run_dir) / "runs" / spec["target"] / "best_adapter"
        if not adapter_dir.exists():
            raise FileNotFoundError(f"adapter missing at {adapter_dir}")
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter_dir)
        resolve_targets(model, spec["base"], spec["arm"])  # arm identity check
    model.eval()

    preds, ok_records, pred_failures = [], [], []
    for batch_records in [records[i:i + batch_size]
                          for i in range(0, len(records), batch_size)]:
        batches = list(make_batches(batch_records, batch_size))
        try:
            p = predict_windows(model, spec["base"], batches, device)
            preds.append(p.numpy())
            ok_records.extend(batch_records)
        except Exception as exc:  # failure is recorded, never silently dropped
            for r in batch_records:
                pred_failures.append({"farm": r["farm"], "turbine": r["turbine"],
                                      "origin": str(r["origin"]),
                                      "reason": f"predict: {type(exc).__name__}: {exc}"})
    preds = np.concatenate(preds, axis=0) if preds else np.zeros((0, C.SHARED["future_points"]))

    residual = spec["block"] != "W_DIRECT"
    rows = []
    for rec, pred in zip(ok_records, preds):
        restore = np.asarray(rec["restore"], dtype=np.float64)
        label_res = np.asarray(rec["label"], dtype=np.float64)
        pred_rest = pred + restore if residual else pred
        label_rest = label_res + restore if residual else label_res
        for j in range(pred.shape[0]):
            rows.append({"farm": rec["farm"], "turbine": rec["turbine"],
                         "origin": rec["origin"],
                         "valid_time": rec["origin"] + (j + 1) * STEP,
                         "lead_idx": j, "lead_hours": (j + 1) / 6.0,
                         "pred": float(pred[j]), "restore": float(restore[j]),
                         "pred_restored": float(pred_rest[j]),
                         "label": float(label_res[j]),
                         "label_restored": float(label_rest[j]),
                         "mask": bool(rec["label_mask"][j])})
    df = pd.DataFrame(rows)
    points_path = root / "points" / f"{spec['target']}.parquet"
    df.to_parquet(points_path, index=False)

    n_failures = len(build_failures) + len(pred_failures)
    df_rest = df[["farm", "turbine", "origin", "lead_idx", "pred_restored",
                  "label_restored", "mask"]].rename(
        columns={"pred_restored": "pred", "label_restored": "label"})
    score_restored = score(df_rest, n_failures, n_keys, spec["block"])
    result = {"restored": score_restored}
    equivalence = None
    if residual:
        df_res = df[["farm", "turbine", "origin", "lead_idx", "pred", "label", "mask"]]
        score_residual = score(df_res, n_failures, n_keys, spec["block"])
        diffs = {}
        for farm in score_restored["farms"]:
            diffs[farm] = {}
            for turbine in score_restored["farms"][farm]["turbines"]:
                a = score_restored["farms"][farm]["turbines"][turbine]
                b = score_residual["farms"][farm]["turbines"][turbine]
                diffs[farm][turbine] = {
                    "rmse_abs_diff": abs(a["rmse"] - b["rmse"]),
                    "mae_abs_diff": abs(a["mae"] - b["mae"]),
                    "n_points": a["n_points"]}
        max_diff = max((d["rmse_abs_diff"] for f in diffs.values()
                        for d in f.values()), default=0.0)
        equivalence = {"per_turbine": diffs, "max_rmse_abs_diff": max_diff,
                       "verified": max_diff < 1e-9}
        result["residual"] = score_residual
        result["equivalence_residual_vs_restored"] = equivalence

    meta = _identity(run_dir, spec, adapter_dir)
    meta.update({
        "n_keys": int(n_keys), "n_windows_built": len(records),
        "n_windows_predicted": len(ok_records),
        "n_build_failures": len(build_failures),
        "n_predict_failures": len(pred_failures),
        "build_failures": build_failures, "predict_failures": pred_failures,
        "limit": limit, "per_farm_limit": per_farm_limit,
        "batch_size": batch_size, "device": device,
        "wall_seconds": time.time() - t0,
        "windows_per_second": len(ok_records) / max(time.time() - t0, 1e-9),
        "points_parquet": str(points_path),
        "all_zero_mask_windows": int(sum(1 for r in ok_records
                                         if not np.asarray(r["label_mask"]).any())),
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(t0)),
        "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    })
    score_path = root / "scores" / f"{spec['target']}.json"
    score_path.write_text(json.dumps(result, indent=1, default=str))
    meta_path = root / "meta" / f"{spec['target']}.json"
    meta_path.write_text(json.dumps(meta, indent=1, default=str))
    print(json.dumps({"target": spec["target"], "score": str(score_path),
                      "meta": str(meta_path), "points": str(points_path),
                      "n_windows": len(ok_records), "n_failures": n_failures,
                      "wall_seconds": meta["wall_seconds"]}, indent=1))
    return result

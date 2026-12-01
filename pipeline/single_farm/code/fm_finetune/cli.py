"""CLI for the K&P fine-tune pipeline.

Commands:
  verify-env     print package versions, model revisions, CUDA truth
  verify-contract  verify the base-fit power contract (md5, evidence,
                 reconstruction, alignment, SCADA cross-check) and write
                 RUN_DIR/contract_verified.json; required before P_BASE_RESIDUAL
  smoke          small-batch end-to-end: freeze check, LoRA update, save/reload,
                 144-step output, mask handling, scoring export (CPU-capable)
  manifest       build the common origin manifest (wind blocks by default,
                 --blocks all adds P_BASE_RESIDUAL once the contract is set);
                 writes manifest_meta.json with the code/config fingerprint
  verify-manifest  hard gate before any dispatch: fingerprint, block/split
                 coverage, common-intersection size, spot rebuild of usable
                 windows; writes manifest/manifest_verified.json
  train <cfg>    run one of the twelve configs (GPU dispatcher only)
  predict-frozen <block> <base>   cache frozen-base predictions as reference
  evaluate <pred_parquet> <block> score a per-point prediction export
  eval-cache <block>  build the cached full-val window set (data only)
  eval-export <target>  full common-val prediction + per-point export + score;
                 target is a config id (fresh base + saved best_adapter) or
                 frozen__<block>__<base> (frozen base reference)
"""

import argparse
import json
import os
import sys
from pathlib import Path

RUN_DIR = Path(os.environ.get("KP_RUN_DIR", "/data2/zian/kp_runs/fm-finetune-20261126"))

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from fm_finetune import configs as C  # noqa: E402


def cmd_verify_env(_args):
    import torch, transformers, peft
    info = {"torch": torch.__version__, "transformers": transformers.__version__,
            "peft": peft.__version__, "cuda_available": torch.cuda.is_available(),
            "models": {b: {"repo": m["repo_id"], "revision": m["revision"]}
                       for b, m in C.MODELS.items()}}
    if torch.cuda.is_available():
        info["gpus"] = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
    print(json.dumps(info, indent=1))


def cmd_verify_contract(args):
    from fm_finetune.data import verify_base_contract
    root = args.contract_root or os.environ.get("KP_BASE_CONTRACT")
    if not root:
        raise SystemExit("give --contract-root or set KP_BASE_CONTRACT")
    report = verify_base_contract(root)
    out = RUN_DIR / "contract_verified.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    report["contract_root"] = str(root)
    out.write_text(json.dumps(report, indent=1, default=str))
    print(json.dumps({"verified": True, "report": str(out)}, indent=1))


def _demo_windows(block, n=4):
    """Real small batch: up to n/2 usable windows from one turbine per farm."""
    import pandas as pd
    from fm_finetune.data import WindowMaker, list_turbines
    maker = WindowMaker(block, C.SHARED["history_points"], C.SHARED["future_points"])
    turbines = list_turbines()
    first_per_farm = []
    seen = set()
    for farm, turbine in turbines:
        if farm not in seen:
            seen.add(farm)
            first_per_farm.append((farm, turbine))
    out = []
    for farm, turbine in first_per_farm:
        got = 0
        for origin in pd.date_range("2023-06-01", "2023-06-05", freq="6h", tz="UTC"):
            rec, _ = maker.make_window(farm, turbine, origin)
            if rec is not None:
                out.append(rec)
                got += 1
            if got >= max(1, n // 2):
                break
    return out[:n]


def cmd_smoke(args):
    import numpy as np
    from fm_finetune.evaluate import per_point_frame, score
    from fm_finetune.models import (attach_lora, batch_loss, check_update_and_reload,
                                    load_base_model, predict_windows)

    report = {}
    block = args.block
    windows = _demo_windows(block, n=4)
    if len(windows) < 2:
        raise SystemExit(f"not enough demo windows for {block}")
    report["window_farms"] = sorted({w["farm"] for w in windows})
    batch = {"hist": np.stack([w["hist"] for w in windows]),
             "label": np.stack([w["label"] for w in windows]),
             "label_mask": np.stack([w["label_mask"] for w in windows])}

    for base in C.BASES:
        entry = {}
        model = load_base_model(base, C.MODELS[base]["snapshot"], device="cpu")
        frozen_before = {n: p.detach().clone() for n, p in list(model.named_parameters())[:20]}
        preds_frozen = predict_windows(model, base, [batch])
        entry["frozen_pred_shape"] = list(preds_frozen.shape)
        assert preds_frozen.shape[1] == 144, "144-step output violated"

        for arm in C.ARMS:
            peft_model, arm_report = attach_lora(load_base_model(base, C.MODELS[base]["snapshot"]),
                                                 base, arm, C.SHARED["lora"])
            chk = check_update_and_reload(
                peft_model, base, arm, C.MODELS[base]["snapshot"], C.SHARED["lora"],
                make_batch=lambda: batch, device="cpu")
            entry[arm] = {**arm_report, **chk}
            del peft_model
        drift = [n for n, p in list(model.named_parameters())[:20]
                 if not __import__("torch").equal(p.detach(), frozen_before[n])]
        entry["frozen_weights_stable"] = not drift
        report[base] = entry

        # mask + scoring export through the real path
        ok = windows
        preds = predict_windows(model, base, [batch]).numpy()
        if block != "W_DIRECT":  # restore targets before scoring
            preds = preds + np.stack([w["restore"] for w in ok])
        labels_restored = []
        for w in ok:
            labels_restored.append({**w, "label": np.asarray(w["label"]) + np.asarray(w["restore"])})
        df, failures = per_point_frame(labels_restored, preds, [])
        out_path = RUN_DIR / "smoke" / f"smoke_points__{block}__{base}.parquet"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        df.to_parquet(out_path)
        entry["scoring"] = score(df, len(failures), len(ok), block)
        entry["points_export"] = str(out_path)

    out = RUN_DIR / "smoke" / f"smoke_report__{block}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=1, default=str))
    print(json.dumps({"report": str(out), "bases": list(report)}, indent=1))


def cmd_manifest(args):
    from fm_finetune.data import build_manifest
    blocks = tuple(C.BLOCKS) if args.blocks == "all" else ("W_DIRECT", "W_NWP_ERROR")
    _, summary = build_manifest(C.SHARED, RUN_DIR / "manifest" / "common_origins.parquet",
                                blocks=blocks)
    print(summary.to_string())


def cmd_verify_manifest(args):
    from fm_finetune.data import verify_manifest
    report = verify_manifest(RUN_DIR, C.SHARED, C.BLOCKS)
    print(json.dumps({"verified": True,
                      "common_usable": report["checks"]["common_usable"],
                      "spot_checked": report["checks"]["spot_checked_windows"],
                      "marker": str(RUN_DIR / "manifest" / "manifest_verified.json")},
                     indent=1))


def cmd_train(args):
    from fm_finetune.train import train_config
    summary = train_config(args.config, RUN_DIR, device=args.device,
                           micro_batch=args.micro_batch, smoke=args.smoke)
    print(json.dumps(summary, indent=1, default=str))


def cmd_predict_frozen(args):
    import numpy as np
    from fm_finetune.data import WindowMaker
    from fm_finetune.models import load_base_model, predict_windows
    from fm_finetune.train import collect_windows, make_batches
    windows = collect_windows(args.block, "val", C.SHARED, RUN_DIR, limit=args.limit,
                              seed=C.SHARED["seed"])
    model = load_base_model(args.base, C.MODELS[args.base]["snapshot"], device=args.device)
    preds = predict_windows(model, args.base, list(make_batches(windows, 16)), args.device)
    out = RUN_DIR / "frozen" / f"frozen__{args.block}__{args.base}.npz"
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, preds=preds.numpy(),
                        keys=np.array([[w["farm"], w["turbine"], str(w["origin"])] for w in windows]))
    print(json.dumps({"windows": len(windows), "out": str(out)}))


def cmd_evaluate(args):
    import pandas as pd
    from fm_finetune.evaluate import score
    df = pd.read_parquet(args.pred_parquet)
    print(json.dumps(score(df, 0, df.groupby(["turbine", "origin"]).ngroups, args.block),
                     indent=1, default=str))


def cmd_eval_cache(args):
    from fm_finetune.full_eval import cache_windows
    print(json.dumps(cache_windows(args.block, C.SHARED, RUN_DIR), indent=1))


def cmd_eval_export(args):
    from fm_finetune.full_eval import run_eval
    run_eval(args.target, RUN_DIR, device=args.device, limit=args.limit,
             batch_size=args.batch_size, per_farm_limit=args.per_farm_limit)


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("verify-env").set_defaults(fn=cmd_verify_env)
    p = sub.add_parser("verify-contract")
    p.add_argument("--contract-root", default=None)
    p.set_defaults(fn=cmd_verify_contract)
    p = sub.add_parser("smoke")
    p.add_argument("--block", default="W_DIRECT", choices=C.BLOCKS)
    p.set_defaults(fn=cmd_smoke)
    p = sub.add_parser("manifest")
    p.add_argument("--blocks", default="wind", choices=["wind", "all"])
    p.set_defaults(fn=cmd_manifest)
    p = sub.add_parser("verify-manifest")
    p.set_defaults(fn=cmd_verify_manifest)
    p = sub.add_parser("train")
    p.add_argument("config", choices=[c["config_id"] for c in C.CONFIGS])
    p.add_argument("--device", default="cuda")
    p.add_argument("--micro-batch", type=int, default=8)
    p.add_argument("--smoke", action="store_true")
    p.set_defaults(fn=cmd_train)
    p = sub.add_parser("predict-frozen")
    p.add_argument("block", choices=C.BLOCKS)
    p.add_argument("base", choices=C.BASES)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--device", default="cuda")
    p.set_defaults(fn=cmd_predict_frozen)
    p = sub.add_parser("evaluate")
    p.add_argument("pred_parquet")
    p.add_argument("block", choices=C.BLOCKS)
    p.set_defaults(fn=cmd_evaluate)
    p = sub.add_parser("eval-cache")
    p.add_argument("block", choices=C.BLOCKS)
    p.set_defaults(fn=cmd_eval_cache)
    p = sub.add_parser("eval-export")
    p.add_argument("target")
    p.add_argument("--device", default="cuda")
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--per-farm-limit", type=int, default=None)
    p.set_defaults(fn=cmd_eval_export)
    args = ap.parse_args()
    args.fn(args)


if __name__ == "__main__":
    main()

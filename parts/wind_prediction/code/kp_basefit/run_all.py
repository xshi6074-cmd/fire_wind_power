"""Pipeline driver: runs all stages, logs every command to commands.log.

Usage:
  python -m kp_basefit.run_all [config.json]            # full run
  python -m kp_basefit.run_all config.pilot.json        # small pilot run
  python -m kp_basefit.run_all config.json --stages features,train_base
"""
from __future__ import annotations

import json
import sys
import time
import traceback

from .common import load_config, run_root

STAGES = {
    "nwp_stats": "kp_basefit.build_nwp_stats",
    "features": "kp_basefit.build_features",
    "train_base": "kp_basefit.train_base",
    "baselines": "kp_basefit.predict_baselines",
    "contracts": "kp_basefit.build_contracts",
    "checks": "kp_basefit.checks",
    "score": "kp_basefit.score_val",
}


def run(config_path: str | None, stage_names: list[str]) -> dict:
    cfg = load_config(config_path)
    log_path = run_root(cfg) / "commands.log"
    summary = {}
    for name in stage_names:
        import importlib
        module = importlib.import_module(STAGES[name])
        entry = {"stage": name, "config": cfg["_config_path"],
                 "start_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())}
        started = time.time()
        try:
            result = module.main(config_path)
            entry.update(exit=0, seconds=round(time.time() - started, 2))
            summary[name] = {"exit": 0, "seconds": entry["seconds"]}
        except Exception:
            entry.update(exit=1, seconds=round(time.time() - started, 2),
                         traceback=traceback.format_exc())
            summary[name] = {"exit": 1, "traceback": entry["traceback"]}
            with open(log_path, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(entry, default=str) + "\n")
            raise
        with open(log_path, "a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry, default=str) + "\n")
    return summary


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    config = args[0] if args else None
    names = list(STAGES)
    for arg in sys.argv[1:]:
        if arg.startswith("--stages="):
            names = arg.split("=", 1)[1].split(",")
    print(json.dumps(run(config, names), indent=1, default=str))

"""Score the validation predictions through the authoritative entry."""
from __future__ import annotations

import time

from .common import load_config, stage_dir
from .score import write_outputs


def main(config_path: str | None = None) -> dict:
    cfg = load_config(config_path)
    started = time.time()
    result = write_outputs(cfg, stage_dir(cfg, "pred") / "val_predictions.parquet",
                           stage_dir(cfg, "metrics"))
    result["wall_seconds"] = round(time.time() - started, 2)
    return result


if __name__ == "__main__":
    import sys
    main(sys.argv[1] if len(sys.argv) > 1 else None)

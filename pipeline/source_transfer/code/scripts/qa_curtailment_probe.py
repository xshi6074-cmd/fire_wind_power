"""Probe unlabelled curtailment on 30-day windows and full 2023."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.block1.qa import curtailment  # noqa: E402

START = pd.Timestamp("2023-08-02", tz="UTC")
END = pd.Timestamp("2023-09-01", tz="UTC")

if __name__ == "__main__":
    out = {}
    for site in ("kelmarsh", "penmanshiel"):
        out[site] = {
            "30d": curtailment.probe(site, START, END),
            "2023": curtailment.probe(site),
        }
    print(json.dumps(out, indent=1))
    Path("data/qa/curtailment_probe.json").write_text(json.dumps(out, indent=1))

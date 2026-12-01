"""Rebuild data/cleaned/_summary.csv from the cleaned parquet files.

Useful after a partial rerun, when the per-run summary may hold stale rows.
"""

from __future__ import annotations

import re
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.block1.cleaning import CLEANED, FLAG_ORDER, summarise


def main() -> None:
    rows = []
    for path in sorted(CLEANED.glob("*/*.parquet")):
        site = path.parent.name
        year = int(re.search(r"_(\d{4})\.parquet$", path.name).group(1))
        cols = ["turbine_id", "valid"] + FLAG_ORDER
        df = pd.read_parquet(path, columns=cols)
        rows.append(summarise(df, site, year))
    out = pd.DataFrame(rows).sort_values(["site", "year"])
    out.to_csv(CLEANED / "_summary.csv", index=False)
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()

"""Rebuild data/physical/_summary.csv from the P_phy parquet files."""

from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.block1.physical import PHYSICAL, p_phy_summary


def main() -> None:
    rows = []
    for path in sorted(PHYSICAL.glob("*/*_p_phy_*.parquet")):
        site = path.parent.name
        year = int(path.stem.split("_")[-1])
        pphy = pd.read_parquet(path)
        rows.append(p_phy_summary(site, year, pphy))
    out = pd.DataFrame(rows).sort_values(["site", "year"])
    out.to_csv(PHYSICAL / "_summary.csv", index=False)
    print(out.to_string(index=False))


if __name__ == "__main__":
    main()

"""Fetch the pinned K&P inputs and audit the SCADA files without training a model."""

import argparse
import csv
import hashlib
import io
import json
import re
import subprocess
from collections import defaultdict
from pathlib import Path
from urllib.parse import quote
from zipfile import ZipFile

import numpy as np
import pandas as pd


RECORDS = {"Kelmarsh": 16807551, "Penmanshiel": 16807304}
FILES = {
    "Kelmarsh": {
        "Kelmarsh_SCADA_2022_4457.zip": "b695d2b21cd5a236b2e690e0a43df5ab",
        "Kelmarsh_SCADA_2023_5961.zip": "685d9589347d1866f6f2cfe45b9af4f4",
        "Kelmarsh_WT_dataSignalMapping.csv": "ca8fe399ab15ae7111d3214c632efd36",
        "Kelmarsh_WT_static.csv": "af3a038f0f7fddfc1608ad0bfc8cf5ba",
    },
    "Penmanshiel": {
        "Penmanshiel_SCADA_2022_WT01-10_4462.zip": "91351469cdeb3ca95be1a0414dcfec8f",
        "Penmanshiel_SCADA_2022_WT11-15_4463.zip": "5f4743133a9cf65ad33de139b43f96b4",
        "Penmanshiel_SCADA_2023_02_WT_01-10_5981.zip": "05ac6e90b516fa30db05dfe6361099a7",
        "Penmanshiel_SCADA_2023_03_WT_01-10_5982.zip": "6fae49a3603dd2a503126e5e518eaf55",
        "Penmanshiel_SCADA_2023_Q2_WT_01-10_5977.zip": "7ed1d095183469e399054695b8c4fb5e",
        "Penmanshiel_SCADA_2023_Q3 Q4_WT_01-10_5973.zip": "f201240d4072dd4a5a8492725eb49787",
        "Penmanshiel_SCADA_2023_WT_11-15_5964.zip": "813ad4635cf50b9d96b253ee53175086",
        "Penmanshiel_WT_dataSignalMapping.xlsx": "2eae1b84a014619268a6e4f53e6b1c91",
        "Penmanshiel_WT_static.csv": "c4cd4191234c1a67a391fe5d2978256b",
    },
}
TURBINES = {"Kelmarsh": range(1, 7), "Penmanshiel": [n for n in range(1, 16) if n != 3]}
STEP = pd.Timedelta("10min")
FIRST = pd.Timestamp("2023-01-01", tz="UTC")
LAST = pd.Timestamp("2024-01-01", tz="UTC")
TIMESTAMP = "# Date and time"
AVAILABILITY = "Data Availability"
SIGNALS = {
    "Wind speed (m/s)": "wind_speed_ms",
    "Wind direction (°)": "wind_direction_deg",
    "Power (kW)": "power_kw",
    "Ambient temperature (°C)": "ambient_temperature_c",
}
REQUIRED = [TIMESTAMP, AVAILABILITY, "Wind speed (m/s)", "Power (kW)"]


def checksum(file):
    with file.open("rb") as handle:
        return hashlib.file_digest(handle, "md5").hexdigest()


def fetch(root):
    for farm, files in FILES.items():
        directory = root / "raw" / farm
        directory.mkdir(parents=True, exist_ok=True)
        for name, expected in files.items():
            file = directory / name
            if file.exists():
                if checksum(file) != expected:
                    raise ValueError(f"Existing file fails checksum: {file}")
                continue
            partial = file.with_name(f"{name}.partial")
            url = f"https://zenodo.org/records/{RECORDS[farm]}/files/{quote(name)}?download=1"
            print(f"Downloading {farm}/{name}", flush=True)
            subprocess.run(
                ["curl", "--fail", "--location", "--retry", "3", "--connect-timeout", "15",
                 "--continue-at", "-", "--output", str(partial), url],
                check=True,
            )
            if checksum(partial) != expected:
                raise ValueError(f"Downloaded file fails checksum: {partial}")
            partial.replace(file)


def read_member(archive, member, label):
    with archive.open(member) as content:
        head = io.TextIOWrapper(content, encoding="utf-8-sig")
        for line_number, line in enumerate(head):
            candidate = next(csv.reader([line]), [])
            if candidate and candidate[0].strip() == TIMESTAMP:
                headers = [name.strip() for name in candidate]
                break
            if line_number >= 24:
                raise ValueError(f"No SCADA header near the top of {member}")
        else:
            raise ValueError(f"Empty SCADA file: {member}")
        if missing := set(REQUIRED).difference(headers):
            raise ValueError(f"{member}: required fields missing: {sorted(missing)}")
        columns = [field for field in [*SIGNALS, TIMESTAMP, AVAILABILITY] if field in headers]
        frame = pd.read_csv(head, names=headers, usecols=columns)
    times = pd.to_datetime(frame.pop(TIMESTAMP), utc=True, format="mixed", errors="coerce")
    if label == "start":
        times += STEP
    invalid = times.isna() | times.ne(times.dt.floor("10min"))
    observed = frame.apply(pd.to_numeric, errors="coerce").replace([np.inf, -np.inf], np.nan)
    observed = observed.rename(columns=SIGNALS)
    observed.index = pd.DatetimeIndex(times, name="timestamp")
    inside = ~invalid & times.ge(FIRST - pd.Timedelta(days=7) + STEP) & times.lt(LAST)
    return observed.loc[inside.to_numpy()], int(invalid.sum()), headers


def audit(root, label):
    output = root / ("audit_raw_timestamps" if label == "raw" else "scada")
    output.mkdir(parents=True, exist_ok=True)
    stamps = pd.date_range(FIRST - pd.Timedelta(days=7) + STEP, LAST, freq=STEP, inclusive="left")
    inventories, coverage = [], []
    for farm, files in FILES.items():
        by_unit = defaultdict(list)
        for name, expected in files.items():
            file = root / "raw" / farm / name
            if not file.exists() or checksum(file) != expected:
                raise ValueError(f"Missing or invalid input: {file}")
            if file.suffix != ".zip":
                continue
            with ZipFile(file) as archive:
                for member in archive.namelist():
                    match = re.fullmatch(rf"Turbine_Data_{farm}_(\d+)_.*\.csv", Path(member).name, re.I)
                    if not match:
                        continue
                    unit = int(match[1])
                    frame, invalid, fields = read_member(archive, member, label)
                    inventories.append({"farm": farm, "archive": name, "member": member, "turbine": unit,
                                        "rows_in_window": len(frame), "bad_timestamps": invalid, "fields": fields})
                    by_unit[unit].append(frame)
        if unexpected := set(by_unit).difference(TURBINES[farm]):
            raise ValueError(f"{farm}: unexpected turbine IDs {sorted(unexpected)}")
        for unit in TURBINES[farm]:
            frames = by_unit[unit]
            data = pd.concat(frames) if frames else pd.DataFrame(index=pd.DatetimeIndex([], tz="UTC"))
            data = data.reindex(columns=[AVAILABILITY, *SIGNALS.values()])
            if not data.index.is_unique:
                # Equal duplicates are harmless. Conflicting values are withheld field by field.
                distinct = data.groupby(level=0).nunique(dropna=False)
                merged = data[~data.index.duplicated(keep="first")]
                conflict = distinct.gt(1)
                data = merged.mask(conflict)
            else:
                conflict = pd.DataFrame(False, index=data.index, columns=data.columns)
            present = pd.Series(True, index=data.index).reindex(stamps, fill_value=False)
            data = data.reindex(stamps).rename_axis("timestamp")
            data["scada_valid"] = data[AVAILABILITY].eq(1)
            data["wind_speed_ms"] = data["wind_speed_ms"].mask(data["wind_speed_ms"].lt(0))
            data.loc[~data["scada_valid"], list(SIGNALS.values())] = np.nan
            data["had_raw_row"] = present
            data["duplicate_conflict"] = conflict.any(axis=1).reindex(stamps, fill_value=False)
            for month, period in data.groupby(data.index.strftime("%Y-%m")):
                counts = period[list(SIGNALS.values())].count().to_dict()
                coverage.append({"farm": farm, "turbine": unit, "month": month, "expected_rows": len(period),
                                 "raw_rows": int(period["had_raw_row"].sum()),
                                 "quality_rows": int(period["scada_valid"].sum()),
                                 "conflict_rows": int(period["duplicate_conflict"].sum()), **counts})
            if label != "raw":
                data.to_parquet(output / f"{farm}_{unit:02d}.parquet")
    if not inventories:
        raise ValueError("No SCADA members matched. Check the archive inventory and naming.")
    (output / "inventory.json").write_text(json.dumps(inventories, ensure_ascii=False, indent=2), encoding="utf-8")
    pd.DataFrame(coverage).to_csv(output / "coverage_by_turbine_month.csv", index=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["fetch", "audit"])
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--timestamp-label", choices=["raw", "start", "end"], default="raw",
                        help="Use raw for coverage only until source interval labeling is confirmed.")
    args = parser.parse_args()
    if args.action == "fetch":
        fetch(args.root)
    else:
        audit(args.root, args.timestamp_label)


if __name__ == "__main__":
    main()

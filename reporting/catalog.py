"""Validate the curated result catalog and print a readable index.

Only checks discoverability, never claims scientific verification.
"""
import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def check(entries):
    seen = set()
    for entry in entries:
        for key in ("id", "module", "protocol", "status", "record"):
            if not entry.get(key):
                raise ValueError(f"missing {key}: {entry}")
        if entry["id"] in seen:
            raise ValueError(f"duplicate result id: {entry['id']}")
        seen.add(entry["id"])
        if entry["module"] not in {"inputs", "physics", "wind", "power", "transfer"}:
            raise ValueError(f"unknown module: {entry['module']}")
        record = (ROOT / entry["record"]).resolve()
        if not record.is_relative_to(ROOT) or not record.is_file():
            raise ValueError(f"missing or outside-repository record: {entry['record']}")
    return len(seen)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--check", action="store_true")
    args = ap.parse_args()
    entries = json.loads((ROOT / "results/catalog.json").read_text(encoding="utf-8"))
    count = check(entries)
    if args.check:
        print(f"{count} result records reachable; scientific status unchanged")
    else:
        print("| Result | Module | Protocol | Status | Record |\n| --- | --- | --- | --- | --- |")
        for e in entries:
            print(f"| {e['id']} | {e['module']} | {e['protocol']} | {e['status']} | {e['record']} |")


if __name__ == "__main__":
    main()

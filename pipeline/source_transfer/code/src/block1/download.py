"""Block 1 / Phase 1: raw data acquisition.

Downloads the open SCADA datasets (Kelmarsh v4, Penmanshiel v3) from Zenodo,
pulls ERA5 single-level reanalysis through CDS, and audits the sources that
cannot be fetched automatically (SDWPF, GEFCom2014).

Every downloaded file is recorded in ``data/raw/_manifest.jsonl`` together with
its Zenodo DOI, licence, md5 and byte size, so the raw layer stays traceable.

Examples
--------
    python -m src.block1.download zenodo --site kelmarsh --years 2016-2024
    python -m src.block1.download zenodo --site all --years 2016-2017
    python -m src.block1.download era5 --start-year 2016 --end-year 2023
    python -m src.block1.download status
"""

from __future__ import annotations

import argparse
import concurrent.futures as cf
import hashlib
import json
import os
import re
import sys
import threading
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
MANIFEST = RAW / "_manifest.jsonl"

ZENODO = {
    "kelmarsh": {
        "record": 16807551,
        "version": "v4",
        "doi": "10.5281/zenodo.16807551",
        "license": "CC-BY-4.0",
        "title": "Kelmarsh wind farm data",
    },
    "penmanshiel": {
        "record": 16807304,
        "version": "v3",
        "doi": "10.5281/zenodo.16807304",
        "license": "CC-BY-4.0",
        "title": "Penmanshiel wind farm data",
    },
}

# Auxiliary files that are always useful (static metadata, signal mapping, layout).
AUX_PATTERNS = ("_WT_static.csv", "_WT_dataSignalMapping", ".kmz")

ERA5_VARIABLES = [
    "100m_u_component_of_wind",
    "100m_v_component_of_wind",
    "10m_u_component_of_wind",
    "10m_v_component_of_wind",
    "surface_pressure",
    "2m_temperature",
]

# Kelmarsh (52.40 N, -0.94 E) and Penmanshiel (55.90 N, -2.30 E) bounding box.
ERA5_AREA = [56.5, -3.5, 54.5, 0.5]  # N, W, S, E

LOCAL_SOURCES = {
    "sdwpf": {
        "title": "KDD Cup 2022 SDWPF",
        "url": "https://aistudio.baidu.com/competition/detail/152",
        "path": RAW / "sdwpf",
        "license": "KDD Cup 2022 / Baidu AI Studio competition data (research use)",
        "note": "134 turbines, 10-min, 2020-2022; full parquet + KDD Cup 245-day split",
    },
    "gefcom2014": {
        "title": "GEFCom2014 Track 4 (wind)",
        "url": "https://www.drhongtao.com/gefcom",
        "path": RAW / "gefcom2014",
        "license": "GEFCom2014 data (research use; cite Hong et al. 2016)",
        "note": "10 zones, hourly, 2012-2013; NWP u/v at 10 m and 100 m",
    },
}


@dataclass
class RemoteFile:
    key: str
    url: str
    size: int
    md5: str


# --------------------------------------------------------------------------- #
# helpers
# --------------------------------------------------------------------------- #
def parse_years(spec: str | None) -> list[int] | None:
    """Parse ``2016-2018`` / ``2016,2018`` / ``2016`` into a year list."""
    if not spec:
        return None
    years: set[int] = set()
    for part in spec.split(","):
        part = part.strip()
        if "-" in part:
            lo, hi = part.split("-", 1)
            years.update(range(int(lo), int(hi) + 1))
        elif part:
            years.add(int(part))
    return sorted(years)


def md5sum(path: Path) -> str:
    digest = hashlib.md5()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


_MANIFEST_LOCK = threading.Lock()


def record_manifest(entry: dict) -> None:
    RAW.mkdir(parents=True, exist_ok=True)
    with _MANIFEST_LOCK, MANIFEST.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(entry, ensure_ascii=False) + "\n")


def already_recorded(path: Path, md5: str) -> bool:
    if not MANIFEST.exists():
        return False
    rel = path.relative_to(ROOT).as_posix() if path.is_absolute() else str(path)
    with MANIFEST.open("r", encoding="utf-8") as fh:
        for line in fh:
            try:
                entry = json.loads(line)
            except json.JSONDecodeError:
                continue
            if entry.get("path") == rel and entry.get("md5") == md5:
                return True
    return False


def download(url: str, dest: Path, *, expected_md5: str | None = None,
             expected_size: int | None = None, retries: int = 3,
             quiet: bool = False) -> Path:
    """Streamed download with resume + md5 verification."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_suffix(dest.suffix + ".part")

    if dest.exists() and expected_size and dest.stat().st_size == expected_size:
        if not expected_md5 or md5sum(dest) == expected_md5:
            if not quiet:
                print(f"  [skip] {dest.name} already complete")
            return dest

    for attempt in range(1, retries + 1):
        have = part.stat().st_size if part.exists() else 0
        if expected_size and have == expected_size:
            os.replace(part, dest)
            break
        headers = {"Range": f"bytes={have}-"} if have else {}
        try:
            with requests.get(url, headers=headers, stream=True, timeout=(30, 120)) as r:
                if r.status_code == 416 and have:
                    os.replace(part, dest)
                    break
                r.raise_for_status()
                mode = "ab" if have and r.status_code == 206 else "wb"
                if mode == "wb":
                    have = 0
                total = expected_size or (int(r.headers.get("Content-Length", 0)) + have)
                t0, last = time.time(), 0.0
                with part.open(mode) as fh:
                    for chunk in r.iter_content(chunk_size=1 << 20):
                        fh.write(chunk)
                        have += len(chunk)
                        now = time.time()
                        if now - last > 5 and not quiet:
                            last = now
                            speed = have / max(now - t0, 1e-6) / 1e6
                            pct = 100 * have / total if total else 0
                            print(f"\r  {dest.name}: {have/1e6:7.1f}/{total/1e6:7.1f} MB "
                                  f"({pct:5.1f}%) {speed:5.2f} MB/s", end="", flush=True)
                if not quiet:
                    print()
            if expected_size and part.stat().st_size < expected_size:
                raise IOError(f"incomplete: {part.stat().st_size}/{expected_size} bytes")
            os.replace(part, dest)
            break
        except Exception as exc:  # noqa: BLE001 - retry loop
            if not quiet:
                print(f"\n  [warn] attempt {attempt}/{retries} failed: {exc}")
            if attempt == retries:
                raise
            time.sleep(5 * attempt)

    if expected_md5:
        actual = md5sum(dest)
        if actual != expected_md5:
            dest.unlink(missing_ok=True)
            raise ValueError(f"md5 mismatch for {dest.name}: {actual} != {expected_md5}")
    if not quiet:
        print(f"  [done] {dest.name} ({dest.stat().st_size/1e6:.1f} MB)")
    return dest


# --------------------------------------------------------------------------- #
# zenodo
# --------------------------------------------------------------------------- #
def list_record_files(site: str, session: requests.Session) -> list[RemoteFile]:
    meta = ZENODO[site]
    url = f"https://zenodo.org/api/records/{meta['record']}"
    resp = session.get(url, timeout=60)
    resp.raise_for_status()
    payload = resp.json()
    files = []
    for item in payload["files"]:
        files.append(
            RemoteFile(
                key=item["key"],
                url=item["links"]["self"],
                size=int(item["size"]),
                md5=item["checksum"].split(":", 1)[-1],
            )
        )
    return files


def file_year(key: str) -> int | None:
    match = re.search(r"SCADA_(20\d{2})", key)
    return int(match.group(1)) if match else None


def download_zenodo(site: str, years: list[int] | None, *, dry_run: bool = False,
                    workers: int = 1) -> None:
    meta = ZENODO[site]
    session = requests.Session()
    files = list_record_files(site, session)
    print(f"[{site}] {meta['title']} ({meta['version']}, {meta['doi']}, {meta['license']})")

    selected: list[RemoteFile] = []
    for f in files:
        year = file_year(f.key)
        if year is not None:
            if years is None or year in years:
                selected.append(f)
        elif any(p in f.key for p in AUX_PATTERNS):
            selected.append(f)

    # oldest years first so early field checks can start quickly
    selected.sort(key=lambda f: (file_year(f.key) or 0, f.key))
    total = sum(f.size for f in selected)
    print(f"  {len(selected)} files, {total/1e9:.2f} GB, workers={workers}")

    def fetch(f: RemoteFile) -> None:
        dest = RAW / site / f.key
        download(f.url, dest, expected_md5=f.md5, expected_size=f.size,
                 quiet=workers > 1)
        record_manifest(
            {
                "source": "zenodo",
                "site": site,
                "version": meta["version"],
                "doi": meta["doi"],
                "license": meta["license"],
                "key": f.key,
                "url": f.url,
                "md5": f.md5,
                "bytes": f.size,
                "path": dest.relative_to(ROOT).as_posix(),
                "downloaded_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            }
        )
        if workers > 1:
            print(f"  [done] {f.key}")

    if dry_run:
        for f in selected:
            print(f"  [dry] {f.key} {f.size/1e6:.1f} MB")
        return

    if workers <= 1:
        for f in selected:
            fetch(f)
        return

    with cf.ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(fetch, f): f for f in selected}
        for fut in cf.as_completed(futures):
            fut.result()  # surfaces the first failure after all workers drain


# --------------------------------------------------------------------------- #
# era5
# --------------------------------------------------------------------------- #
ERA5_QUARTERS = {
    1: ["01", "02", "03"],
    2: ["04", "05", "06"],
    3: ["07", "08", "09"],
    4: ["10", "11", "12"],
}


def _era5_request(year: int, months: list[str], area: list[float]) -> dict:
    return {
        "product_type": "reanalysis",
        "variable": ERA5_VARIABLES,
        "year": str(year),
        "month": months,
        "day": [f"{d:02d}" for d in range(1, 32)],
        "time": [f"{h:02d}:00" for h in range(24)],
        "area": area,
        "data_format": "netcdf",
    }


def _merge_era5(parts: list[Path], target: Path) -> None:
    import xarray as xr

    datasets = [xr.open_dataset(p) for p in parts]
    try:
        merged = xr.concat(datasets, dim="time").sortby("time")
        merged.to_netcdf(target)
    finally:
        for ds in datasets:
            ds.close()


def download_era5(start_year: int, end_year: int, area: list[float]) -> None:
    rc = ROOT / "configs" / ".cdsapirc"
    if rc.exists():
        os.environ.setdefault("CDSAPI_RC", str(rc))
    try:
        import cdsapi
    except ImportError:
        sys.exit("cdsapi 未安装：pip install cdsapi")

    if not (Path.home() / ".cdsapirc").exists() and not os.environ.get("CDSAPI_KEY") \
            and not rc.exists():
        sys.exit(
            "缺少 CDS 凭证。请先注册 https://cds.climate.copernicus.eu ，"
            "把 API key 写入 ~/.cdsapirc 或 configs/.cdsapirc 后重跑。"
        )

    client = cdsapi.Client()
    out_dir = RAW / "era5"
    out_dir.mkdir(parents=True, exist_ok=True)
    for year in range(start_year, end_year + 1):
        target = out_dir / f"era5_uk_{year}.nc"
        if target.exists():
            print(f"  [skip] {target.name} exists")
            continue

        # CDS caps the number of fields per request; a full year x 6 variables
        # is over the limit, so fetch quarter by quarter and merge afterwards.
        parts: list[Path] = []
        for quarter, months in ERA5_QUARTERS.items():
            part = out_dir / f".era5_uk_{year}_q{quarter}.nc"
            if not part.exists():
                print(f"  [cds] {year} Q{quarter} ...", flush=True)
                try:
                    client.retrieve(
                        "reanalysis-era5-single-levels",
                        _era5_request(year, months, area),
                        str(part),
                    )
                except Exception as exc:  # noqa: BLE001
                    if "licence" in str(exc).lower():
                        sys.exit(
                            "CDS 返回 403：数据集许可协议尚未接受。请登录 CDS，在 "
                            "https://cds.climate.copernicus.eu/datasets/reanalysis-era5-single-levels"
                            "?tab=download#manage-licences 点击接受 Licence to use Copernicus Products，"
                            "然后重跑本命令。"
                        )
                    raise
            parts.append(part)

        print(f"  [merge] {year} ...", flush=True)
        _merge_era5(parts, target)
        for part in parts:
            part.unlink(missing_ok=True)

        record_manifest(
            {
                "source": "era5",
                "site": "uk_box",
                "dataset": "reanalysis-era5-single-levels",
                "variables": ERA5_VARIABLES,
                "area": area,
                "year": year,
                "path": target.relative_to(ROOT).as_posix(),
                "license": "Copernicus licence (free, attribution)",
                "downloaded_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            }
        )


OPENMETEO_SITES = {
    "kelmarsh": (52.401461, -0.943105),
    "penmanshiel": (55.903676, -2.291962),
}

OPENMETEO_URL = "https://archive-api.open-meteo.com/v1/archive"
OPENMETEO_VARIABLES = [
    "temperature_2m",
    "surface_pressure",
    "relative_humidity_2m",
    "wind_speed_10m",
    "wind_direction_10m",
    "wind_speed_100m",
    "wind_direction_100m",
]


def download_openmeteo(start_year: int, end_year: int) -> None:
    """ERA5-derived hourly point series for the two UK farms (CDS fallback).

    The CDS queue can be very slow; Open-Meteo serves the same ERA5 fields as a
    light JSON API.  Stored under data/raw/era5/ with an explicit provenance
    note so it is never confused with an official CDS download.
    """
    import pandas as pd

    out_dir = RAW / "era5"
    out_dir.mkdir(parents=True, exist_ok=True)
    for site, (lat, lon) in OPENMETEO_SITES.items():
        target = out_dir / f"openmeteo_{site}_{start_year}_{end_year}.parquet"
        if target.exists():
            print(f"  [skip] {target.name} exists")
            continue
        params = {
            "latitude": lat,
            "longitude": lon,
            "start_date": f"{start_year}-01-01",
            "end_date": f"{end_year}-12-31",
            "hourly": ",".join(OPENMETEO_VARIABLES),
            "wind_speed_unit": "ms",
            "timezone": "UTC",
        }
        print(f"  [open-meteo] {site} {start_year}-{end_year} ...")
        resp = requests.get(OPENMETEO_URL, params=params, timeout=180)
        resp.raise_for_status()
        payload = resp.json()
        hourly = payload["hourly"]
        frame = pd.DataFrame(
            {
                "timestamp_utc": pd.to_datetime(hourly["time"]),
                "temp_c": hourly["temperature_2m"],
                "pressure_pa": [p * 100.0 if p is not None else None
                                for p in hourly["surface_pressure"]],
                "rh_pct": hourly["relative_humidity_2m"],
                "ws10_ms": hourly["wind_speed_10m"],
                "wd10_deg": hourly["wind_direction_10m"],
                "ws100_ms": hourly["wind_speed_100m"],
                "wd100_deg": hourly["wind_direction_100m"],
            }
        )
        frame.insert(0, "site", site)
        frame.to_parquet(target, index=False)
        record_manifest(
            {
                "source": "open-meteo",
                "site": site,
                "dataset": "archive-api (ERA5-derived)",
                "variables": OPENMETEO_VARIABLES,
                "latitude": lat,
                "longitude": lon,
                "path": target.relative_to(ROOT).as_posix(),
                "license": "Open-Meteo CC-BY-4.0; ERA5 (Copernicus) underlying data",
                "downloaded_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            }
        )
        print(f"  [done] {target.name} ({len(frame):,} rows)")


def ingest_local(source: str) -> None:
    """Register datasets that were downloaded by hand (SDWPF, GEFCom2014)."""
    meta = LOCAL_SOURCES[source]
    root = meta["path"]
    if not root.exists():
        sys.exit(f"{root} 不存在，请先把 {meta['title']} 放到该目录")

    files = [
        p for p in sorted(root.rglob("*"))
        if p.is_file() and not p.name.startswith(".") and p.suffix != ".swp"
    ]
    added, total = 0, 0
    for path in files:
        digest = md5sum(path)
        if already_recorded(path, digest):
            continue
        record_manifest(
            {
                "source": "local",
                "dataset": source,
                "path": path.relative_to(ROOT).as_posix(),
                "md5": digest,
                "bytes": path.stat().st_size,
                "license": meta["license"],
                "note": meta["note"],
                "ingested_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            }
        )
        added += 1
        total += path.stat().st_size
    print(f"[{source}] {len(files)} files on disk, {added} newly registered "
          f"({total / 1e6:.1f} MB)")


# --------------------------------------------------------------------------- #
# status / CLI
# --------------------------------------------------------------------------- #
def status() -> None:
    print(f"raw root: {RAW}")
    for site, meta in ZENODO.items():
        files = sorted((RAW / site).glob("*")) if (RAW / site).exists() else []
        size = sum(f.stat().st_size for f in files if f.is_file())
        print(f"  {site:12s} {len(files):3d} files {size/1e9:6.2f} GB  ({meta['version']})")
    for name, meta in LOCAL_SOURCES.items():
        folder = meta["path"]
        files = [f for f in folder.rglob("*") if f.is_file()] if folder.exists() else []
        size = sum(f.stat().st_size for f in files)
        print(f"  {name:12s} {len(files):3d} files {size/1e9:6.2f} GB  (local)")
    era5 = [p for p in (RAW / "era5").glob("*") if p.is_file()] if (RAW / "era5").exists() else []
    print(f"  {'era5':12s} {len(era5):3d} files")
    if MANIFEST.exists():
        with MANIFEST.open(encoding="utf-8") as fh:
            print(f"  manifest: {sum(1 for _ in fh)} entries -> {MANIFEST}")


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p_zen = sub.add_parser("zenodo", help="download Kelmarsh / Penmanshiel SCADA")
    p_zen.add_argument("--site", choices=["kelmarsh", "penmanshiel", "all"], default="all")
    p_zen.add_argument("--years", default=None, help="e.g. 2016-2018 or 2016,2018")
    p_zen.add_argument("--workers", type=int, default=8,
                       help="parallel file downloads (Zenodo throttles per connection)")
    p_zen.add_argument("--dry-run", action="store_true")

    p_era = sub.add_parser("era5", help="download ERA5 single-level reanalysis")
    p_era.add_argument("--start-year", type=int, default=2016)
    p_era.add_argument("--end-year", type=int, default=2024)
    p_era.add_argument("--area", type=float, nargs=4, default=ERA5_AREA,
                       metavar=("N", "W", "S", "E"))

    p_ing = sub.add_parser("ingest", help="register hand-downloaded SDWPF / GEFCom2014")
    p_ing.add_argument("--source", choices=["sdwpf", "gefcom2014", "all"], default="all")

    p_om = sub.add_parser("openmeteo", help="ERA5-derived hourly point series (CDS fallback)")
    p_om.add_argument("--start-year", type=int, default=2016)
    p_om.add_argument("--end-year", type=int, default=2024)

    sub.add_parser("status", help="show what is already on disk")

    args = parser.parse_args(argv)
    if args.command == "status":
        status()
        return
    if args.command == "zenodo":
        sites = list(ZENODO) if args.site == "all" else [args.site]
        years = parse_years(args.years)
        for site in sites:
            download_zenodo(site, years, dry_run=args.dry_run, workers=args.workers)
        return
    if args.command == "era5":
        download_era5(args.start_year, args.end_year, args.area)
        return
    if args.command == "openmeteo":
        download_openmeteo(args.start_year, args.end_year)
        return
    if args.command == "ingest":
        sources = list(LOCAL_SOURCES) if args.source == "all" else [args.source]
        for source in sources:
            ingest_local(source)


if __name__ == "__main__":
    main()

"""Read only the two farm grid points from the protocol's GEFS archive."""
import argparse
import concurrent.futures
import hashlib
import json
import sys
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / '.weather_deps'))
import icechunk
import numpy as np
import pandas as pd
import xarray as xr

OUT = ROOT / 'data/weather/gefs'
COLLECTION = 'https://stac.dynamical.org/noaa-gefs-forecast-35-day/collection.json'
VARIABLES = ['wind_u_80m', 'wind_v_80m', 'temperature_80m', 'pressure_80m']
DATES = ['2023-02-08', '2023-05-08', '2023-08-08', '2023-11-08']


def save_json(path, value):
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--date', action='append')
    parser.add_argument('--metadata-only', action='store_true')
    args = parser.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    request = urllib.request.Request(COLLECTION, headers={'User-Agent': 'wind-baseline-research/1.0'})
    with urllib.request.urlopen(request, timeout=40) as response:
        raw = response.read()
    collection = json.loads(raw)
    (OUT / 'collection.json').write_bytes(raw)
    href = collection['assets']['icechunk-https']['href']
    repo = icechunk.Repository.open(icechunk.http_storage(href))
    previous_source = OUT / 'source.json'
    previous = json.loads(previous_source.read_text(encoding='utf-8')) if previous_source.exists() else None
    session = repo.readonly_session(snapshot_id=previous['snapshot']) if previous else repo.readonly_session('main')
    ds = xr.open_zarr(session.store, chunks=None)
    grid = {}
    for farm, record in [('Kelmarsh', '16807551'), ('Penmanshiel', '16807304')]:
        static = pd.read_csv(ROOT / f'data/raw/{record}/{farm}_WT_static.csv', encoding='utf-8-sig').dropna(subset=['Latitude', 'Longitude'])
        lat, lon = static[['Latitude', 'Longitude']].mean().tolist()
        grid[farm] = {'farm_centroid_lat': lat, 'farm_centroid_lon': lon,
                      'latitude': float(ds.latitude.sel(latitude=lat, method='nearest')),
                      'longitude': float(ds.longitude.sel(longitude=lon, method='nearest'))}
    metadata = {'collection': COLLECTION, 'asset': href, 'snapshot': str(session.snapshot_id),
                'downloaded_utc': datetime.now(timezone.utc).isoformat(), 'grid': grid,
                'variables': {v: dict(ds[v].attrs) for v in VARIABLES},
                'dimensions': dict(ds.sizes), 'availability_lag_hours': 6,
                'availability_note': 'Protocol assumption, not measured historical dissemination latency',
                'lead_hours_kept': list(range(0, 73, 3)), 'ensemble_members': 31}
    save_json(OUT / 'source.json', metadata)
    print(json.dumps(metadata, ensure_ascii=False), flush=True)
    if args.metadata_only:
        return
    dates = args.date or sorted({str(t.date()) for day in DATES
                                for t in pd.date_range(pd.Timestamp(day) - pd.Timedelta(days=9), day, freq='D')})
    point_ds = ds[VARIABLES].sel(
        latitude=xr.DataArray([grid[f]['latitude'] for f in grid], dims='farm'),
        longitude=xr.DataArray([grid[f]['longitude'] for f in grid], dims='farm'),
        lead_time=slice(np.timedelta64(0, 'h'), np.timedelta64(72, 'h')))

    def acquire(day):
        path = OUT / f'{day}.npz'
        receipt = path.with_suffix('.json')
        if path.exists() and receipt.exists():
            entry = json.loads(receipt.read_text(encoding='utf-8'))
            assert hashlib.sha256(path.read_bytes()).hexdigest() == entry['sha256']
            assert entry['snapshot'] == metadata['snapshot']
            return entry
        for attempt in range(3):
            try:
                subset = point_ds.sel(init_time=day).load()
                arrays = {v: subset[v].transpose('farm', 'ensemble_member', 'lead_time').values for v in VARIABLES}
                arrays['lead_hours'] = subset.lead_time.values / np.timedelta64(1, 'h')
                arrays['ensemble_member'] = subset.ensemble_member.values
                arrays['farms'] = np.array(list(grid))
                assert all(arrays[v].shape == (2, 31, 25) for v in VARIABLES)
                assert all(np.isfinite(arrays[v]).all() for v in VARIABLES), f'Missing GEFS member/step in {day}'
                np.savez_compressed(path, **arrays)
                entry = {'init_time_utc': day + 'T00:00:00Z',
                         'available_time_utc': day + 'T06:00:00Z',
                         'snapshot': metadata['snapshot'], 'path': path.name,
                         'sha256': hashlib.sha256(path.read_bytes()).hexdigest(),
                         'bytes': path.stat().st_size,
                         'ranges': {v: [float(arrays[v].min()), float(arrays[v].max())] for v in VARIABLES}}
                save_json(receipt, entry)
                print(f'GEFS {day}: 2 sites x 31 members x 25 leads x 4 fields', flush=True)
                return entry
            except Exception:
                if attempt == 2:
                    raise
                time.sleep(2)
    with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
        entries = list(pool.map(acquire, dates))
    save_json(OUT / 'manifest.json', {'source': metadata, 'batches': entries})


if __name__ == '__main__':
    main()

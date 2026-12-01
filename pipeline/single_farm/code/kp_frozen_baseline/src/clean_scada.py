"""Stream raw archives, retain first per-turbine timestamp, preserve target gaps."""
import argparse
import csv
import io
import json
import re
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
FIELDS = {'Wind speed (m/s)': 'wind_speed', 'Power (kW)': 'power_kw'}
GRID = pd.date_range('2023-01-01', '2024-01-01', freq='10min', inclusive='left', tz='UTC')

def read_member(archive, member, cache):
    audit_path = cache.with_suffix('.json')
    if cache.exists() and audit_path.exists():
        return json.loads(audit_path.read_text(encoding='utf-8'))
    with archive.open(member) as binary:
        stream = io.TextIOWrapper(binary, encoding='utf-8-sig', newline=None)
        preamble = []
        for _ in range(60):
            line = stream.readline()
            if line.startswith('# Date and time,'):
                names = next(csv.reader([line]))
                break
            preamble.append(line.strip())
        else:
            raise ValueError(f'No recognized CSV header: {member}')
        selected = {names[0]: 'raw_timestamp', **FIELDS}
        for column in names:
            if column.startswith('Wind direction ('):
                selected[column] = 'wind_direction'
            if column.startswith('Nacelle ambient temperature ('):
                selected[column] = 'ambient_temperature'
        if any(column not in names for column in FIELDS):
            raise ValueError(f'Missing target column: {member}')
        position = stream.tell()
        first_line = stream.readline()
        while not first_line.strip():
            first_line = stream.readline()
        extra = len(next(csv.reader([first_line]))) - len(names)
        if extra not in (0, 1):
            raise ValueError(f'Unexpected row width: {member}')
        read_names = names + (['__trailing'] if extra else [])
        stream.seek(position)
        parts, seen = [], set()
        total = duplicates = malformed = conflicting = 0
        unique_values = {}
        for chunk in pd.read_csv(stream, names=read_names, usecols=list(selected),
                                 index_col=False, chunksize=100000):
            total += len(chunk)
            chunk = chunk.rename(columns=selected)
            chunk['raw_timestamp'] = pd.to_datetime(chunk.raw_timestamp, utc=True, errors='coerce')
            malformed += int(chunk.raw_timestamp.isna().sum())
            chunk = chunk[chunk.raw_timestamp.notna()]
            # This retains source order, including across read chunks. Never sort first.
            within = chunk.duplicated('raw_timestamp', keep='first')
            repeated = within | chunk.raw_timestamp.isin(seen)
            duplicates += int(repeated.sum())
            for row in chunk.loc[repeated & chunk.power_kw.notna(), ['raw_timestamp','power_kw']].itertuples(index=False):
                previous = unique_values.get(row.raw_timestamp)
                if previous is not None and np.isfinite(previous) and not np.isclose(previous, row.power_kw):
                    conflicting += 1
            first = chunk[~repeated].copy()
            seen.update(first.raw_timestamp)
            unique_values.update(zip(first.raw_timestamp, first.power_kw))
            parts.append(first)
        frame = pd.concat(parts, ignore_index=True)
    frame['source_member'] = member
    cache.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(cache, index=False)
    audit = {'archive': archive.filename, 'member': member, 'preamble': preamble,
             'columns': selected, 'raw_rows': total, 'duplicate_rows': duplicates,
             'unique_rows': len(frame), 'malformed_timestamp_rows': malformed,
             'later_conflicting_power_rows': conflicting,
             'raw_first': str(frame.raw_timestamp.min()), 'raw_last': str(frame.raw_timestamp.max()),
             'power_valid_first_copy': int(frame.power_kw.notna().sum()),
             'wind_valid_first_copy': int(frame.wind_speed.notna().sum())}
    audit_path.write_text(json.dumps(audit, indent=2, ensure_ascii=False), encoding='utf-8')
    print(f'{member}: {total:,} -> {len(frame):,}; duplicates={duplicates:,}', flush=True)
    return audit

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--farm', required=True, choices=['Kelmarsh','Penmanshiel'])
    parser.add_argument('--archive', help='Optional archive filename for parallel cache preparation')
    parser.add_argument('--cache-only', action='store_true')
    args = parser.parse_args()
    record = '16807551' if args.farm == 'Kelmarsh' else '16807304'
    raw = ROOT / 'data/raw' / record
    archives = sorted(raw.glob('*2023*.zip'))
    if args.archive:
        archives = [path for path in archives if path.name == args.archive]
    if not archives:
        raise ValueError('No completed 2023 archives')
    cache_dir = ROOT / 'data/fragments' / args.farm
    audits, turbine_paths = [], {}
    for path in archives:
        with zipfile.ZipFile(path) as archive:
            for member in archive.namelist():
                match = re.match(rf'Turbine_Data_{args.farm}_(\d+)_', Path(member).name)
                if not match:
                    continue
                turbine = int(match.group(1))
                cache = cache_dir / (Path(member).stem + '.parquet')
                audits.append(read_member(archive, member, cache))
                turbine_paths.setdefault(turbine, []).append(cache)
    if args.cache_only:
        return
    metadata = pd.read_csv(raw / f'{args.farm}_WT_static.csv').dropna(subset=['Title'])
    summaries = []
    destination = ROOT / 'data/clean' / args.farm
    destination.mkdir(parents=True, exist_ok=True)
    for turbine, paths in sorted(turbine_paths.items()):
        frame = pd.concat([pd.read_parquet(p) for p in paths], ignore_index=True)
        overlap = int(frame.duplicated('raw_timestamp').sum())
        frame = frame.drop_duplicates('raw_timestamp', keep='first')
        # Conservative availability: interpret a raw stamp as a bin start and expose its
        # 10-minute average at stamp+10min. Raw stamps are retained for later verification.
        frame['timestamp'] = frame.raw_timestamp + pd.Timedelta(minutes=10)
        off_grid = int((frame.timestamp.dt.floor('10min') != frame.timestamp).sum())
        if off_grid:
            raise ValueError('Off-grid timestamps require explicit review')
        frame = frame.set_index('timestamp').sort_index().reindex(GRID)
        frame.index.name = 'timestamp'
        frame['row_present'] = frame.raw_timestamp.notna()
        for field in ['wind_speed','power_kw','wind_direction','ambient_temperature']:
            if field not in frame:
                frame[field] = np.nan
            frame[field] = pd.to_numeric(frame[field], errors='coerce')
            frame.loc[~np.isfinite(frame[field]), field] = np.nan
        frame['negative_wind_flag'] = frame.wind_speed.lt(0)
        frame.loc[frame.negative_wind_flag, 'wind_speed'] = np.nan
        frame['negative_power_flag'] = frame.power_kw.lt(0)
        row = metadata.loc[metadata.Title.str.extract(r'(\d+)$', expand=False).astype(int) == turbine].iloc[0]
        rating = float(row['Rated power (kW)'])
        frame['above_rated_flag'] = frame.power_kw.gt(rating)
        frame['farm'], frame['turbine'], frame['rated_power_kw'] = args.farm, turbine, rating
        frame['wind_valid'], frame['power_valid'] = frame.wind_speed.notna(), frame.power_kw.notna()
        frame.to_parquet(destination / f'WT{turbine:02d}_2023.parquet')
        mask = frame.wind_valid | frame.power_valid
        summaries.append({'farm': args.farm, 'turbine': turbine, 'grid_rows': len(frame),
                          'observed_rows': int(frame.row_present.sum()), 'cross_file_duplicate_rows': overlap,
                          'valid_wind': int(frame.wind_valid.sum()), 'valid_power': int(frame.power_valid.sum()),
                          'negative_wind_masked': int(frame.negative_wind_flag.sum()),
                          'negative_power_retained': int(frame.negative_power_flag.sum()),
                          'zero_power_retained': int(frame.power_kw.eq(0).sum()),
                          'above_rated_retained': int(frame.above_rated_flag.sum()),
                          'first_valid': str(frame.index[mask].min()), 'last_valid': str(frame.index[mask].max()),
                          'rated_power_kw': rating, 'model': row.Model,
                          'wind_min': frame.wind_speed.min(), 'wind_max': frame.wind_speed.max(),
                          'power_min': frame.power_kw.min(), 'power_max': frame.power_kw.max()})
    out = ROOT / 'outputs/cleaning'
    out.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(summaries).to_csv(out / f'{args.farm}_quality.csv', index=False, encoding='utf-8-sig')
    (out / f'{args.farm}_file_audit.json').write_text(json.dumps(audits, indent=2, ensure_ascii=False), encoding='utf-8')
    print(pd.DataFrame(summaries).to_string(index=False), flush=True)

if __name__ == '__main__':
    main()

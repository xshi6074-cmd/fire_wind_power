"""Download fixed-version public records with checksummed, immutable raw files."""
import argparse
import concurrent.futures
import hashlib
import json
import time
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / 'data' / 'raw'

def fetch(url, target, expected=None):
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists():
        data_hash = hashlib.md5(target.read_bytes()).hexdigest()
        if expected is None or data_hash == expected.removeprefix('md5:'):
            return
        raise ValueError(f'Existing file checksum mismatch: {target}')
    partial = target.with_suffix(target.suffix + '.part')
    for attempt in range(4):
        try:
            request = urllib.request.Request(url, headers={'User-Agent': 'wind-baseline-research/1.0'})
            with urllib.request.urlopen(request, timeout=90) as response, partial.open('wb') as output:
                count = 0
                milestone = 32 * 1024 * 1024
                while block := response.read(64 * 1024):
                    output.write(block)
                    count += len(block)
                    if count >= milestone:
                        print(f'{target.name}: {count // (1024*1024)} MB', flush=True)
                        milestone += 32 * 1024 * 1024
            if expected:
                actual = hashlib.md5(partial.read_bytes()).hexdigest()
                if actual != expected.removeprefix('md5:'):
                    raise ValueError(f'Checksum mismatch for {target.name}')
            partial.replace(target)
            print(f'Downloaded {target.name}: {target.stat().st_size:,} bytes', flush=True)
            return
        except Exception:
            if attempt == 3:
                raise
            time.sleep(2 * (attempt + 1))

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--metadata', action='store_true')
    parser.add_argument('--record')
    parser.add_argument('--file', action='append', default=[])
    args = parser.parse_args()
    if args.metadata:
        records = ['23171808', '16807551', '16807304']
        def get_record(record):
            path = RAW / record / 'record.json'
            fetch(f'https://zenodo.org/api/records/{record}', path)
            content = json.loads(path.read_text(encoding='utf-8'))
            print(record, content['metadata']['title'], flush=True)
            for entry in content['files']:
                print(entry['key'], entry['size'], entry.get('checksum'), flush=True)
        with concurrent.futures.ThreadPoolExecutor(max_workers=3) as pool:
            list(pool.map(get_record, records))
    else:
        content = json.loads((RAW / args.record / 'record.json').read_text(encoding='utf-8'))
        entries = [entry for entry in content['files'] if entry['key'] in args.file]
        if len(entries) != len(args.file):
            raise ValueError('Requested file absent in record')
        def download_entry(entry):
            target = RAW / args.record / entry['key']
            url = f"https://zenodo.org/records/{args.record}/files/{urllib.parse.quote(entry['key'])}?download=1"
            fetch(url, target, entry.get('checksum'))
            manifest = {'record': args.record, 'url': url,
                        'downloaded_utc': datetime.now(timezone.utc).isoformat(),
                        'bytes': target.stat().st_size, 'source_checksum': entry.get('checksum'),
                        'sha256': hashlib.sha256(target.read_bytes()).hexdigest()}
            target.with_suffix(target.suffix + '.source.json').write_text(json.dumps(manifest, indent=2), encoding='utf-8')
        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            list(pool.map(download_entry, entries))

if __name__ == '__main__':
    main()

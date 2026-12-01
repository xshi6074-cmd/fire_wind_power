"""Fetch pinned public upstream code and weights into this benchmark only."""
import argparse
import hashlib
import io
import json
import time
import urllib.request
import zipfile
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCES = {
    'timestral': ('mistralai/timestral', 'a534bdbd244d64f3d9d743f46c7bf6fc330ed4ff'),
    'timesfm': ('google-research/timesfm', '918df02c9d366b2145bc5876135fa2131d3ed2a6'),
}
MODELS = ['mistralai/Timestral-5M', 'mistralai/Timestral-28M',
          'mistralai/Timestral-123M', 'mistralai/Timestral-209M',
          'google/timesfm-3.0-pytorch']

def read_url(url, extra_headers=None):
    request = urllib.request.Request(url, headers={'User-Agent': 'wind-baseline-research/1.0', **(extra_headers or {})})
    return urllib.request.urlopen(request, timeout=60)

def sources():
    for name, (repo, commit) in SOURCES.items():
        dest = ROOT / 'third_party' / f'{name}-{commit[:8]}'
        if (dest / 'source_manifest.json').exists():
            print(f'Cached source {name}', flush=True)
            continue
        url = f'https://codeload.github.com/{repo}/zip/{commit}'
        with read_url(url) as response:
            data = response.read()
        dest.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            for entry in archive.infolist():
                relative = Path(*Path(entry.filename).parts[1:])
                if not relative.parts:
                    continue
                target = (dest / relative).resolve()
                if not target.is_relative_to(dest.resolve()):
                    raise ValueError('Unsafe archive path')
                if entry.is_dir():
                    target.mkdir(parents=True, exist_ok=True)
                else:
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_bytes(archive.read(entry))
        (dest / 'source_manifest.json').write_text(json.dumps({
            'repository': repo, 'commit': commit, 'url': url,
            'archive_sha256': hashlib.sha256(data).hexdigest(),
        }, indent=2), encoding='utf-8')
        print(f'Downloaded source {name}: {len(data)} bytes', flush=True)

def weights(selected):
    for repo in selected:
        dest = ROOT / 'models' / repo.split('/')[1]
        dest.mkdir(parents=True, exist_ok=True)
        meta_path = dest / 'hub_metadata.json'
        if meta_path.exists():
            meta = json.loads(meta_path.read_text(encoding='utf-8'))
        else:
            with read_url(f'https://huggingface.co/api/models/{repo}?blobs=true') as response:
                meta = json.load(response)
            meta_path.write_text(json.dumps(meta, indent=2), encoding='utf-8')
        revision = meta['sha']
        files = []
        for item in meta['siblings']:
            name = item['rfilename']
            if name not in ['config.json', 'model.safetensors', 'README.md', 'LICENSE', 'LICENSE.txt']:
                continue
            target = dest / name
            expected = item.get('lfs', {}).get('sha256')
            if not target.exists():
                url = f'https://huggingface.co/{repo}/resolve/{revision}/{name}'
                temp = target.with_suffix(target.suffix + '.part')
                for attempt in range(8):
                    try:
                        offset = temp.stat().st_size if temp.exists() else 0
                        headers = {'Range': f'bytes={offset}-'} if offset else {}
                        with read_url(url, headers) as response:
                            if offset and response.status != 206:
                                # Some mirrors ignore Range; never append a whole file to a partial.
                                offset = 0
                            output = temp.open('ab' if offset else 'wb')
                            count = offset
                            milestone = (offset//(128*1024*1024)+1)*128*1024*1024
                            try:
                                while block := response.read(1024 * 1024):
                                    output.write(block)
                                    count += len(block)
                                    if count >= milestone:
                                        print(f'{repo} {name}: {count // 1024**2} MiB', flush=True)
                                        milestone += 128 * 1024 * 1024
                            finally:
                                output.close()
                        if expected and hashlib.sha256(temp.read_bytes()).hexdigest() != expected:
                            raise ValueError(f'Weight SHA256 mismatch: {repo}')
                        temp.replace(target)
                        break
                    except Exception as error:
                        print(f'Retry {attempt+1} for {repo}/{name}: {type(error).__name__}: {error}',flush=True)
                        if attempt == 7:
                            raise
                        time.sleep(2)
            actual = hashlib.sha256(target.read_bytes()).hexdigest()
            if expected and actual != expected:
                raise ValueError(f'Cached weight mismatch: {repo}')
            files.append({'file': name, 'bytes': target.stat().st_size,
                          'sha256': actual, 'hub_lfs_sha256': expected})
            print(f'Verified {repo}/{name}: {target.stat().st_size} bytes', flush=True)
        if not (dest / 'config.json').exists() or not (dest / 'model.safetensors').exists():
            raise ValueError(f'Unexpected model file layout: {repo}')
        (dest / 'source_manifest.json').write_text(json.dumps({
            'repository': repo, 'revision': revision,
            'downloaded_utc': datetime.now(timezone.utc).isoformat(), 'files': files,
        }, indent=2), encoding='utf-8')

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--sources', action='store_true')
    parser.add_argument('--weights', action='store_true')
    parser.add_argument('--model', action='append', choices=MODELS)
    args = parser.parse_args()
    if args.sources:
        sources()
    if args.weights:
        weights(args.model or MODELS)

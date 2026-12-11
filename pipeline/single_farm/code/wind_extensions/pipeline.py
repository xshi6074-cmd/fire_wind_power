"""Preflight the ENTIRE local plan, optionally run cells sequentially.

Default is check-only. Failed or partial run directories are never overwritten.
Resumption skips a cell only when its summary config and cache hashes match.
"""
from pathlib import Path
import argparse
import json
import subprocess
import sys
from .data import load,split_check,digest


def preflight(plan):
    index=json.loads((plan/'index.json').read_text(encoding='utf-8'))
    from .run import check_bundle
    configs=[];validated={}
    for name in index['cells']:
        path=plan/f'{name}.json';cfg=json.loads(path.read_text(encoding='utf-8'))
        paths=tuple(cfg[s] for s in ['train','select','report'])
        if paths not in validated:
            d={s:load(cfg[s]) for s in ['train','select','report']}
            check_bundle(cfg,d)
            validated[paths]=bool(all("grid" in v for v in d.values()))
        if cfg.get('raw_grid',False) and not validated[paths]:
            raise ValueError(f'{name}: raw grid missing')
        if cfg['arm']=='direct_recursive':
            if not cfg.get('snapshot') or not Path(cfg['snapshot']).is_dir():
                raise ValueError(f'{name}: missing local snapshot')
        configs.append((name,path,cfg))
    return configs


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--plan',required=True);ap.add_argument('--out',required=True)
    ap.add_argument('--execute',action='store_true')
    a=ap.parse_args();plan=Path(a.plan);out=Path(a.out)
    cells=preflight(plan)  # All dependencies checked before the first training.
    out.mkdir(parents=True,exist_ok=True)
    for name,path,cfg in cells:
        dst=out/name
        if not a.execute:
            continue
        if dst.exists():
            summary=dst/'summary.json'
            if not summary.exists():
                raise ValueError(f'partial cell needs review; refusing overwrite: {dst}')
            old=json.loads(summary.read_text(encoding='utf-8'))
            hashes={s:digest(cfg[s]) for s in ['train','select','report']}
            if old.get('config')!=cfg or old.get('cache_sha256')!=hashes or old.get('checkpoint_sha256')!=digest(dst/'checkpoint.pt'):
                raise ValueError(f'changed cell/checkpoint needs a new output directory: {name}')
            continue
        with (out/f'{name}.log').open('w',encoding='utf-8') as log:
            subprocess.run([sys.executable,'-m','wind_extensions.run','--config',str(path),'--out',str(dst)],
                           stdout=log,stderr=subprocess.STDOUT,check=True)
    (out/'pipeline.json').write_text(json.dumps({'preflight_cells':len(cells),
        'mode':'execute' if a.execute else 'check_only','plan':str(plan.resolve())},indent=2),encoding='utf-8')


if __name__=='__main__':
    main()

"""Portable window cache, provenance and strict temporal split checks."""
from pathlib import Path
import hashlib
import json
import numpy as np

STEP=600_000_000_000


def digest(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):
            h.update(chunk)
    return h.hexdigest()


def validate(d):
    n,h=d['label'].shape
    for key in ['base','restore','mask']:
        if d[key].shape!=(n,h):
            raise ValueError(f'wrong shape: {key}')
    if d['features'].shape!=(n,h,12) or d['hist'].ndim!=2 or d['hist'].shape[0]!=n or d['hist'].shape[1]<2:
        raise ValueError('wrong features/history shape')
    if n==0 or h not in (6,24,144) or d['mask'].dtype!=np.bool_:
        raise ValueError('empty cache, invalid horizon or non-boolean mask')
    for key in ['hist','base','restore']:
        if not np.isfinite(d[key]).all():
            raise ValueError(f'nonfinite {key}')
    if not np.isfinite(d['label'][d['mask']]).all() or not d['mask'].any():
        raise ValueError('invalid labels or empty window')
    for key in ['origin_ns','init_ns','farm','turbine','base_fit_end_ns']:
        if d[key].shape!=(n,):
            raise ValueError(f'wrong metadata shape: {key}')
    if (d['init_ns']>d['origin_ns']-7*3600_000_000_000).any():
        raise ValueError('NWP unavailable at origin')
    keys=list(zip(d['farm'],d['turbine'],d['origin_ns']))
    if len(set(keys))!=n:
        raise ValueError('duplicate forecast key')
    # Base fit includes train and model-selection labels: future OOF required.
    if (d['base_fit_end_ns']>d['origin_ns']).any():
        raise ValueError('baseline fit/selection labels extend beyond forecast origin')
    if 'base_fit_start_ns' in d:
        if d['base_fit_start_ns'].shape!=(n,) or (d['base_fit_start_ns']>d['base_fit_end_ns']).any():
            raise ValueError('invalid baseline fitting interval')
    if 'grid' in d and (d['grid'].shape!=(n,h,6,9,9) or not np.isfinite(d['grid']).all()):
        raise ValueError('invalid raw grid shape/values')
    return d


def load(path):
    with np.load(path,allow_pickle=False) as z:
        d={k:z[k] for k in z.files}
    return validate(d)


def split_check(train,select,report):
    # Half-open label populations: all train labels end before select origin.
    for a,b in [(train,select),(select,report)]:
        if a['origin_ns'].max()+a['label'].shape[1]*STEP > b['origin_ns'].min():
            raise ValueError('overlapping train/select/report label intervals')


def save(path, rows):
    d={key:np.stack([r[key] for r in rows]) for key in rows[0]}
    validate(d)
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True)
    if path.exists():
        raise FileExistsError(path)
    np.savez_compressed(path,**d)
    path.with_suffix('.json').write_text(json.dumps({'sha256':digest(path),'windows':len(rows),
        'history_points':d['hist'].shape[1],'horizon':d['label'].shape[1],
        'units':'physical m/s; hist/label are NWP residual; base is restored wind',
        'features':'core.FEATURE_NAMES; NaN means missing; NWP fixed to init_ns'},indent=2),encoding='utf-8')

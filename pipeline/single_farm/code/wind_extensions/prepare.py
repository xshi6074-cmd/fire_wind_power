"""Build caches using authoritative WindowMaker plus locally downloaded grid.

keys.json: list of {farm,turbine,origin}; baseline parquet: strict matching
farm,turbine,origin,lead_idx,pred (RESTORED m/s),fit_end. fit_end must include
all labels used for fitting or selecting that row's baseline checkpoint.
"""
from pathlib import Path
import argparse
import numpy as np
import pandas as pd
from .data import STEP, save


def weather(shard,init_ns,origin_ns,horizon):
    with np.load(shard,allow_pickle=False) as z:
        if pd.Timestamp(str(z['init_time'])).value!=init_ns:
            raise ValueError('grid init differs from WindowMaker selected batch')
        u,v,t,p=[z[k].astype(np.float32) for k in ['wind_u_80m','wind_v_80m','temperature_80m','pressure_80m']]
        lat,lon=z['latitudes'],z['longitudes']
    if u.shape[2:]!=(9,9) or not (u.shape==v.shape==t.shape==p.shape):
        raise ValueError('expected (member,3h lead,9,9) weather fields')
    x,y=np.meshgrid((lon-lon[4])*111.195*np.cos(np.deg2rad(lat[4]))/100,
                    (lat-lat[4])*111.195/100)
    plane=np.column_stack([x.ravel(),y.ravel(),np.ones(81)])
    # Native valid time index: no manufactured 10min weather observations.
    leads=((origin_ns+STEP*np.arange(1,horizon+1)-init_ns)//(18*STEP)).astype(int)
    if min(leads)<0 or max(leads)>=u.shape[1]:
        raise ValueError('grid forecast does not cover horizon')
    speed=np.hypot(u,v);features=[];grids=[]
    for j in leads:
        center=speed[:,j,4,4];gu=u[:,j].mean(0);gv=v[:,j].mean(0)
        field=np.hypot(gu,gv)
        gx,gy,_=np.linalg.lstsq(plane,field.ravel(),rcond=None)[0]
        norm=np.hypot(gu[4,4],gv[4,4])
        ex,ey=(gu[4,4]/norm,gv[4,4]/norm) if norm>1e-6 else (0.,0.)
        par=x*ex+y*ey
        contrast=field[par<0].mean()-field[par>0].mean() if norm>1e-6 else 0.
        grads=[]
        for a in [p[:,j].mean(0)/100,t[:,j].mean(0)]:
            a1,a2,_=np.linalg.lstsq(plane,a.ravel(),rcond=None)[0]
            grads.append(np.hypot(a1,a2))
        ring=field[3:6,3:6]
        change_std=(speed[:,j+1,4,4]-center).std() if j+1<u.shape[1] else np.nan
        features.append([center.mean(),center.std(),np.quantile(center,.1),np.quantile(center,.9),
                         speed[:,j].mean(),contrast,gx*ex+gy*ey,-gx*ey+gy*ex,*grads,
                         field[4,4]-(ring.sum()-field[4,4])/8,change_std])
        grids.append(np.stack([gu,gv,t[:,j].mean(0),p[:,j].mean(0)/100,x,y]))
    return np.asarray(features,dtype=np.float32),np.asarray(grids,dtype=np.float32)


def main():
    import json
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--keys',required=True);ap.add_argument('--baseline',required=True)
    ap.add_argument('--grid-root',required=True);ap.add_argument('--out',required=True)
    ap.add_argument('--horizon',type=int,choices=[6,24,144],required=True)
    a=ap.parse_args(); keys=json.loads(Path(a.keys).read_text(encoding='utf-8'))
    from fm_finetune.data import WindowMaker
    b=pd.read_parquet(a.baseline)
    for col in ['origin','fit_start','fit_end']:
        b[col]=pd.to_datetime(b[col],utc=True)
    if b.duplicated(['farm','turbine','origin','lead_idx']).any():
        raise ValueError('duplicate baseline key')
    groups={k:g.set_index('lead_idx') for k,g in b.groupby(['farm','turbine','origin'])}
    maker=WindowMaker('W_NWP_ERROR',432,144);rows=[];cached={}
    for key in keys:
        origin=pd.Timestamp(key['origin']);origin=origin.tz_localize('UTC') if origin.tzinfo is None else origin.tz_convert('UTC')
        rec,reason=maker.make_window(key['farm'],key['turbine'],origin)
        if rec is None:
            raise ValueError(f'window cannot be built: {key}: {reason}')
        group=groups[(key['farm'],key['turbine'],origin)].loc[np.arange(a.horizon)]
        if group.fit_start.nunique()!=1 or group.fit_end.nunique()!=1:
            raise ValueError('different baseline fit intervals within one trajectory')
        init=pd.Timestamp(rec['nwp_init_future']);cachekey=(key['farm'],origin.value)
        if cachekey not in cached:
            shard=Path(a.grid_root)/key['farm']/f'{init:%Y%m%d}.npz'
            cached[cachekey]=weather(shard,init.value,origin.value,a.horizon)
        f,g=cached[cachekey]
        rows.append(dict(hist=rec['hist'].astype(np.float32),label=rec['label'][:a.horizon],
            restore=rec['restore'][:a.horizon],mask=rec['label_mask'][:a.horizon],
            base=group.pred.to_numpy(dtype=np.float64),features=f,grid=g,
            origin_ns=np.int64(origin.value),init_ns=np.int64(init.value),
            base_fit_start_ns=np.int64(group.fit_start.min().value),
            base_fit_end_ns=np.int64(group.fit_end.max().value),farm=key['farm'],turbine=key['turbine']))
    save(a.out,rows)
    # Persist sources as supplied, hash large parquet by streaming.
    from .data import digest
    provenance={'keys':str(Path(a.keys).resolve()),'keys_sha256':digest(a.keys),
                'baseline':str(Path(a.baseline).resolve()),'baseline_sha256':digest(a.baseline),
                'grid_root':str(Path(a.grid_root).resolve()),'availability_hours':7}
    Path(a.out).with_suffix('.sources.json').write_text(json.dumps(provenance,indent=2),encoding='utf-8')


if __name__=='__main__':
    main()

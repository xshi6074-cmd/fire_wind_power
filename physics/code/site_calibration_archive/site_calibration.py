"""D30/H4-only calibration of physical wind to SCADA measurement scale.

4 bounded coefficients per turbine, fitted before Aug30 20Z. Inputs are
available forecast wind/wake/direction. No claim to identify actual terrain
or a nacelle transfer function without independent free-stream observations.
"""
from pathlib import Path
from functools import lru_cache
import os,sys,json
import numpy as np,pandas as pd
from scipy.optimize import lsq_linear
ROOT=Path(__file__).resolve().parent;FIX=ROOT.parent/'physics_fix_20261201'
CODE=FIX/'repo/parts/wind_prediction/code';E=FIX/'effect'
os.environ['KP_DATA_ROOT']=str(E/'data');os.environ['KP_WAKE_DIR']=str(FIX/'results/wake_v2')
sys.path.insert(0,str(CODE))
from coldstart.arm_blocks import ArmWindowMaker
import physics_power as P

@lru_cache(maxsize=40)
def uv_grid(farm,init):
    path=ROOT/'weather'/(pd.Timestamp(init).strftime('%Y-%m-%d')+'.npz')
    if not path.exists():path=E/'data/raw_gefs'/path.name
    with np.load(path) as z:
        i=list(z['farms']).index(farm);hours=z['lead_hours'];grid=np.arange(433)/6
        return tuple(np.stack([np.interp(grid,hours,row) for row in z[v][i]],axis=1) for v in ['wind_u_80m','wind_v_80m'])

def available_uv(farm,ns):
    inits=((ns-7*P.NANO_HOUR)//P.NANO_DAY)*P.NANO_DAY
    u=np.empty((len(ns),31));v=u.copy()
    for init in np.unique(inits):
        use=inits==init;idx=(ns[use]-init)//(P.NANO_HOUR//6)
        a,b=uv_grid(farm,int(init));u[use]=a[idx];v[use]=b[idx]
    return u,v

def features(base,u,v):
    speed=np.hypot(u,v)
    si=np.divide(-u,speed,out=np.zeros_like(u),where=speed>1e-8).mean(axis=1)
    co=np.divide(-v,speed,out=np.zeros_like(v),where=speed>1e-8).mean(axis=1)
    return np.column_stack([base,np.ones_like(base),si,co])

class CalibratedMaker(ArmWindowMaker):
    def __init__(self):
        super().__init__('wake',stage='report')
        self.parameters=json.loads((ROOT/'site_calibration.json').read_text())['turbines']
    def _wake_b(self,farm,turbine,uv_h,uv_f):
        h,f=super()._wake_b(farm,turbine,uv_h,uv_f)
        beta=np.asarray(self.parameters[turbine]['coefficients'])
        return np.maximum(features(h,*uv_h)@beta,0),np.maximum(features(f,*uv_f)@beta,0)

def main():
    maker=ArmWindowMaker('wake',stage='report');maker._tables={f:dict(np.load(FIX/'results/wake_v2'/f'{f.lower()}.npz')) for f in ['Kelmarsh','Penmanshiel']}
    cutoff=pd.Timestamp('2023-08-30 20:00',tz='UTC');stop=pd.Timestamp('2023-09-01',tz='UTC')
    out={'D':30,'H':24,'fit_end':str(cutoff),'formula':'max(0,a*physical_wind+b+c*mean_member_sin_direction+d*mean_member_cos_direction)',
         'regularization':'fixed 200 pseudo-observations toward [1,0,0,0], scale coefficient penalized by train wind std',
         'limitations':'effective statistical site/measurement calibration, not identified terrain physics; primary H4 only','turbines':{}}
    diag=[]
    for path in sorted((E/'data/scada_keepfirst').glob('*.parquet')):
        t=path.stem;farm=t.split('_')[0]
        d=pd.read_parquet(path);d=d[(d.index>=pd.Timestamp('2023-08-02',tz='UTC'))&(d.index<stop)]
        valid=d.had_raw_row&d.scada_valid&np.isfinite(d.wind_speed_ms)&(d.wind_speed_ms>=0)
        d=d[valid];ns=d.index.as_unit('ns').asi8
        u,v=available_uv(farm,ns);base,_=maker._wake_b(farm,t,(u,v),(u,v))
        X=features(base,u,v);y=d.wind_speed_ms.to_numpy();train=d.index<cutoff
        scale=max(np.std(base[train]),1.)
        reg=np.sqrt(200)*np.diag([scale,1,1,1]);prior=np.array([1.,0.,0.,0.])
        r=lsq_linear(np.vstack([X[train],reg]),np.r_[y[train],reg@prior],bounds=([.5,-3,-2,-2],[1.5,3,2,2]),tol=1e-10)
        assert r.success
        out['turbines'][t]={'coefficients':r.x.tolist(),'n_train':int(train.sum()),'train_last':str(d.index[train][-1])}
        pred=np.maximum(X@r.x,0)
        for period,mask in [('train',train),('D_internal',~train)]:
            for arm,p in [('physical_fixed',base),('calibrated',pred)]:
                e=p[mask]-y[mask];diag.append(dict(turbine=t,farm=farm,period=period,arm=arm,n=len(e),rmse=float(np.sqrt(np.mean(e**2))),bias=float(e.mean())))
    (ROOT/'site_calibration.json').write_text(json.dumps(out,indent=2),encoding='utf-8')
    pd.DataFrame(diag).to_csv(ROOT/'results/site_calibration_diagnostic.csv',index=False)
    print(pd.DataFrame(diag).groupby(['period','farm','arm'])[['rmse','bias']].mean().to_string())

if __name__=='__main__':main()

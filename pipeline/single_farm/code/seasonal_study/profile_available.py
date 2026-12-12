"""Descriptive seasonal distributions on complete-farm observation timestamps."""
import sys
import json
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import wasserstein_distance

sys.path.insert(0,'/data2/zian/workspaces/fire_wind_power-fm/parts/wind_prediction/code')
from fm_finetune.data import WindowMaker, STATIC

maker=WindowMaker('W_DIRECT',432,144)
seasons={1:'winter',2:'winter',3:'spring',4:'spring',5:'spring',6:'summer',7:'summer',8:'summer',9:'autumn',10:'autumn',11:'autumn',12:'winter'}
rows=[];dist=[]
for farm in STATIC:
    columns=[]
    for turbine in STATIC[farm]['turbines']:
        d=maker.scada(turbine)
        columns.append(pd.Series(np.where(d['wind_valid'],d['wind'],np.nan),index=pd.to_datetime(d['ns'],utc=True)))
    matrix=pd.concat(columns,axis=1).loc['2023']
    v=matrix.mean(axis=1)
    season=v.index.month.map(seasons)
    for s in ['winter','spring','summer','autumn']:
        x=v[season==s].dropna();ramp=v.diff().where(v.index.to_series().diff()==pd.Timedelta(minutes=10))[season==s].dropna()
        rows.append(dict(farm=farm,season=s,n=len(x),n_calendar=int((season==s).sum()),
            coverage=len(x)/int((season==s).sum()),mean=x.mean(),std=x.std(),p90=x.quantile(.9),p99=x.quantile(.99),
            ramp_std=ramp.std(),ramp_p99=ramp.abs().quantile(.99)))
    for a,b in [('winter','spring'),('spring','summer'),('summer','autumn'),('autumn','winter')]:
        dist.append(dict(farm=farm,source=a,target=b,wind_wasserstein_ms=wasserstein_distance(v[season==a].dropna(),v[season==b].dropna()),supported_full_source=a in ['spring','summer']))
print(json.dumps(dict(profile=rows,adjacent=dist,note='Available-unit mean on valid wind timestamps; winter combines Jan/Feb/Dec 2023, not a continuous training season.')))

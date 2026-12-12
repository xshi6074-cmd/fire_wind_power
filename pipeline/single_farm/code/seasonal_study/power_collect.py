"""CPU farm-power evaluation using the established D-fit binned-median mapping."""
from pathlib import Path
import os
import sys
import json
import time

os.environ['CUDA_VISIBLE_DEVICES']=''
sys.path.insert(0,'/data2/zian/workspaces/fire_wind_power-fm/parts/wind_prediction/code')
import numpy as np
import pandas as pd
from fm_finetune.data import WindowMaker, STATIC, STEP_NS
from coldstart.power_route import apply_map, score_farm

ROOT=Path(__file__).resolve().parent
MAKER=WindowMaker('W_DIRECT',432,144)


def collect(folder):
    summary=json.loads((folder/'summary.json').read_text());job=summary['job']
    fitted=ROOT/'runs'/job['source'] if job['kind']=='zero' else folder
    meta=json.loads((fitted/'pipeline.json').read_text())
    start=pd.Timestamp(meta['fit_start']);end=pd.Timestamp(meta['fit_end'])
    # Earliest selection origin from run.keys, without using its power labels.
    cutoff=(end-pd.Timedelta(minutes=10*(job['H']+1))-pd.Timedelta(days=1)).ceil('h')
    mapping={}
    for turbine in STATIC[job['farm']]['turbines']:
        s=MAKER.scada(turbine);wind=s['wind'];power=s['power']
        ok=(s['ns']>=start.value)&(s['ns']<cutoff.value)&np.isfinite(wind)&np.isfinite(power)&(wind>=0)&(power>=0)
        assert ok.sum()>=100
        bins=np.clip((wind[ok]/.5).astype(int),0,60)
        med=pd.Series(power[ok]).groupby(bins).median()
        mapping[turbine]={'x':(med.index.to_numpy()*.5+.25).tolist(),'y':med.to_list(),'n_pairs':int(ok.sum())}
    p=pd.read_parquet(folder/'points.parquet')
    for turbine,ix in p.groupby('turbine').groups.items():
        s=MAKER.scada(turbine)
        valid=p.loc[ix,'origin'].astype('int64').to_numpy()+(p.loc[ix,'lead_idx'].to_numpy()+1)*STEP_NS
        indices=np.searchsorted(s['ns'],valid)
        assert np.array_equal(s['ns'][indices],valid)
        p.loc[ix,'power_obs']=s['power'][indices]
        for col in ['pred','qkvo_pred','nwp']:p.loc[ix,col+'_power']=apply_map(mapping[turbine],p.loc[ix,col].values)
    g=p.groupby(['farm','origin','lead_idx'])
    eligible=(g.turbine.nunique()==len(STATIC[job['farm']]['turbines']))&(g.power_obs.count()==len(STATIC[job['farm']]['turbines']))
    truth=g.power_obs.sum()[eligible]
    output={}
    for col in ['pred','qkvo_pred','nwp']:
        total=pd.DataFrame({'pred_total':g[col+'_power'].sum()[eligible],'label_total':truth}).reset_index()
        output[col]=score_farm(total,job['id']+'_'+col,None,job['H'])
    output['mapping']={'fit_start':str(start),'fit_end_exclusive':str(cutoff),'source_season_only':job['kind']=='zero',
                       'note':'zero-shot uses the previous season curve; target-adapted methods fit within target D'}
    (folder/'power_mapping.json').write_text(json.dumps(mapping))
    temp=folder/'power_score.tmp';temp.write_text(json.dumps(output,indent=2));temp.replace(folder/'power_score.json')


if __name__=='__main__':
    while True:
        errors={}
        for file in ROOT.glob('runs/*/summary.json'):
            if (file.parent/'power_score.json').exists():continue
            try:collect(file.parent)
            except Exception as error:errors[file.parent.name]=str(error)
        (ROOT/'power_status.json').write_text(json.dumps({'done':len(list(ROOT.glob('runs/*/power_score.json'))),'errors':errors},indent=2))
        if (ROOT/'status.json').exists():
            status=json.loads((ROOT/'status.json').read_text())
            if status['done']==status['total'] or (not status['pending'] and not status['active']):break
        time.sleep(60)

"""Same-farm seasonal evaluation, with chronological FM folds for correction training."""
import os
import sys
from pathlib import Path
import json
import argparse
import gc
import random
from functools import lru_cache

import numpy as np
import pandas as pd
import torch
from peft import PeftModel

LEGACY=Path('/data2/zian/workspaces/fire_wind_power-fm/parts/wind_prediction/code')
EXT=Path('/data2/zian/kp_runs/wind-extensions-20261203/code')
sys.path[:0]=[str(LEGACY),str(EXT)]
from fm_finetune import configs as C, models
from fm_finetune.data import WindowMaker, STATIC, STEP_NS
from fm_finetune.data import daily_run_inits_ns
from fm_finetune.train import make_batches, set_seed
from fm_finetune.evaluate import score
from coldstart import train_lora as trainer
from wind_extensions.core import Correction, masked_mse, stable_clip_grad_norm_
from wind_extensions.run import fit_stats, tensor_batch, infer

ROOT=Path(__file__).resolve().parent
GRID=Path('/data2/zian/kp_runs/wind-extensions-20261203/gefs-grid')


class SeasonalWindowMaker(WindowMaker):
    """Cover the registered 2023 seasons; keep the original +7h issue rule."""
    def run_inits(self, farm):
        if farm not in self._runs:
            self._runs[farm] = daily_run_inits_ns('2022-12-20', '2023-12-31')
        return self._runs[farm]


def keys(farm,start,end,horizon,report=False):
    start,end=pd.Timestamp(start),pd.Timestamp(end)
    maker=SeasonalWindowMaker('W_NWP_ERROR',432,144)
    low=start if report else start+pd.Timedelta(days=3)
    high=end-pd.Timedelta(minutes=10*(horizon+1))
    selection_low=high-pd.Timedelta(days=1)
    training_high=selection_low-pd.Timedelta(minutes=10*horizon)
    groups={'train':[],'select':[],'report':[]};failures={}
    for origin in pd.date_range(low.ceil('h'),high.floor('h'),freq='1h'):
        split='report' if report else ('select' if origin>=selection_low else 'train')
        if not report and training_high<origin<selection_low:continue
        for turbine in STATIC[farm]['turbines']:
            rec,reason=maker.make_window(farm,turbine,origin)
            if rec is None or not rec['label_mask'][:horizon].any():
                failures[str(reason)]=failures.get(str(reason),0)+1
                continue
            groups[split].append({'farm':farm,'turbine':turbine,'origin':str(origin)})
    for split in ['report'] if report else ['train','select']:
        if not groups[split]:raise ValueError(f'Empty {farm} {split} {start} {end}')
    return groups,failures


def records(items,horizon):
    maker=SeasonalWindowMaker('W_NWP_ERROR',432,144)
    return trainer.build_windows(items,horizon,maker)


def train_fm(folder,groups,days,horizon,init=None):
    adapter=folder/'runs'/f'W_NWP_ERROR__chronos2__attn_qkvo__D{days}_H{horizon}__ep30p5min3cap30000'/'best_adapter'
    if adapter.exists() and (adapter.parent/'summary.json').exists():return adapter
    manifest=folder/f'manifests/D{days}_H{horizon}'
    manifest.mkdir(parents=True,exist_ok=True)
    for split in ['train','select']:(manifest/f'{split}_keys.json').write_text(json.dumps(groups[split]))
    original=models.attach_lora
    def attach(base,name,arm,cfg):
        if init is None:return original(base,name,arm,cfg)
        targets=models.resolve_targets(base,name,arm)
        net=PeftModel.from_pretrained(base,str(init),is_trainable=True)
        return net,{'matched_modules':targets,'trainable_params':sum(p.numel() for p in net.parameters() if p.requires_grad)}
    trainer.RUN_ROOT=folder;trainer.attach_lora=attach
    # The native trainer constructs its maker internally, so pass the same
    # seasonal calendar there as used for manifests and inference.
    from coldstart import arm_blocks
    original_maker=arm_blocks.make_window_maker
    def seasonal_maker(wind_arm, cleaning, **kwargs):
        assert wind_arm is None and cleaning=='original'
        return SeasonalWindowMaker('W_NWP_ERROR',432,144)
    arm_blocks.make_window_maker=seasonal_maker
    try:
        trainer.train_cell('chronos2',str(days),horizon)
    finally:
        arm_blocks.make_window_maker=original_maker
    gc.collect();torch.cuda.empty_cache()
    return adapter


def predict_fm(items,horizon,adapter):
    windows=records(items,horizon)
    net=models.load_base_model('chronos2',C.MODELS['chronos2']['snapshot'],device='cuda')
    if adapter:net=PeftModel.from_pretrained(net,str(adapter))
    net.eval()
    result=models.predict_windows(net,'chronos2',list(make_batches(windows,32)),'cuda',horizon=horizon).numpy()[:,:horizon]
    del net;gc.collect();torch.cuda.empty_cache()
    return windows,result


@lru_cache(maxsize=12)
def center_weather(farm,init):
    path=GRID/farm/(pd.Timestamp(init).strftime('%Y%m%d')+'.npz')
    with np.load(path) as z:
        return np.hypot(z['wind_u_80m'][:,:,4,4],z['wind_v_80m'][:,:,4,4]).mean(axis=0)


def bundle(windows,pred,horizon):
    n=len(windows);features=np.full((n,horizon,12),np.nan,dtype=np.float32)
    for i,w in enumerate(windows):
        origin=pd.Timestamp(w['origin']).value;init=pd.Timestamp(w['nwp_init_future']).value
        assert init+7*3600_000_000_000<=origin
        indices=(origin+np.arange(1,horizon+1)*STEP_NS-init)//(18*STEP_NS)
        features[i,:,0]=center_weather(w['farm'],init)[indices]
    restore=np.stack([w['restore'][:horizon] for w in windows])
    return dict(hist=np.stack([w['hist'] for w in windows]),label=np.stack([w['label'][:horizon] for w in windows]),
                restore=restore,mask=np.stack([w['label_mask'][:horizon] for w in windows]),
                base=pred+restore,features=features)


def fit_head(data,out,horizon,init_head=None):
    if out.exists():return out
    cfg={'arm':'recursive' if horizon==144 else 'direct','info':'center','batch':32}
    set_seed(42);net=Correction(cfg['arm'],'center',False,32,False).cuda()
    if init_head:
        payload=torch.load(init_head,map_location='cpu',weights_only=True)
        net.load_state_dict(payload['state']);stats=payload['stats']
    else:stats=fit_stats(data['train'])
    opt=torch.optim.AdamW(net.parameters(),lr=1e-5)
    best=float('inf');best_state=None;stale=0;step=0;history=[]
    rng=np.random.default_rng(42)
    for epoch in range(1,31):
        net.train();ids=rng.permutation(len(data['train']['hist']))
        for start in range(0,len(ids),32):
            b=tensor_batch(data['train'],ids[start:start+32],stats,'cuda')
            if not b['mask'].any():continue
            opt.zero_grad(set_to_none=True)
            loss=masked_mse(net(b['hist'],b['base'],b['features']),b['label']+b['restore'],b['mask'])
            loss.backward();stable_clip_grad_norm_(net.parameters(),1.);opt.step();step+=1
            if step>=30000:break
        pred=infer(net,data['select'],stats,cfg,'cuda')
        d=data['select'];metric=float(((pred-d['label']-d['restore'])[d['mask']]**2).mean())
        if metric<best:
            best=metric;stale=0;best_state={k:v.detach().cpu().clone() for k,v in net.state_dict().items()}
        elif epoch>=3:stale+=1
        history.append({'epoch':epoch,'step':step,'selection_mse':metric})
        (out.parent/'head_progress.json').write_text(json.dumps(history[-1]))
        if stale>=5 or step>=30000:break
    assert best_state is not None
    torch.save({'state':best_state,'stats':stats,'config':cfg,'history':history},out)
    del net;gc.collect();torch.cuda.empty_cache()
    return out


def predict_head(path,data):
    payload=torch.load(path,map_location='cpu',weights_only=True);cfg=payload['config']
    net=Correction(cfg['arm'],'center',False,32,False).cuda();net.load_state_dict(payload['state'])
    output=infer(net,data,payload['stats'],cfg,'cuda')
    del net;torch.cuda.empty_cache()
    return output


def train_pipeline(job):
    out=ROOT/'runs'/job['id'];out.mkdir(parents=True,exist_ok=True)
    (out/'job.json').write_text(json.dumps(job,indent=2))
    h=job['H'];start=pd.Timestamp(job['fit_start']);end=pd.Timestamp(job['fit_end'])
    days=(end-start).days
    middle=start+pd.Timedelta(days=days//2)
    groups,failures=keys(job['farm'],start,end,h)
    prefix,_=keys(job['farm'],start,middle,h)
    source=ROOT/'runs'/job['source'] if job.get('source') else None
    init=json.loads((source/'pipeline.json').read_text()) if source else {}
    prefix_adapter=train_fm(out/'prefix',prefix,(middle-start).days,h,init.get('adapter'))
    final_adapter=train_fm(out/'final',groups,days,h,init.get('adapter'))
    batches={}
    fold_info=[]
    for split in ['train','select']:
        early=[k for k in groups[split] if pd.Timestamp(k['origin'])<middle]
        late=[k for k in groups[split] if pd.Timestamp(k['origin'])>=middle]
        chunks=[]
        for items,adapter,fit_end in [(early,init.get('adapter'),start),(late,prefix_adapter,middle)]:
            if not items:continue
            assert all(pd.Timestamp(k['origin'])>=fit_end for k in items)
            windows,pred=predict_fm(items,h,adapter)
            chunks.append(bundle(windows,pred,h));fold_info.append({'split':split,'n':len(items),'fit_end':str(fit_end),'adapter':str(adapter)})
        batches[split]={k:np.concatenate([c[k] for c in chunks]) for k in chunks[0]}
    head=fit_head(batches,out/'head.pt',h,init.get('head'))
    meta={'adapter':str(final_adapter),'head':str(head),'farm':job['farm'],'fit_start':str(start),'fit_end':str(end),
          'horizon':h,'windows':{k:len(v) for k,v in groups.items() if k!='report'},'failures':failures,'chronological_folds':fold_info}
    (out/'pipeline.json').write_text(json.dumps(meta,indent=2))
    if job.get('report_start'):evaluate(job,meta,out)


def evaluate(job,meta,out):
    assert meta['farm']==job['farm'] and pd.Timestamp(meta['fit_end'])<=pd.Timestamp(job['report_start'])
    h=job['H'];groups,failures=keys(job['farm'],job['report_start'],job['report_end'],h,True)
    windows,pred=predict_fm(groups['report'],h,meta['adapter'])
    data=bundle(windows,pred,h);corrected=predict_head(meta['head'],data)
    # Fresh load consistency for the entire deployed correction module.
    replay=predict_head(meta['head'],{k:v[:2] for k,v in data.items()})
    assert np.allclose(corrected[:2],replay,atol=1e-5,rtol=1e-5)
    rows=[]
    for i,w in enumerate(windows):
        for lead in range(h):rows.append({'farm':w['farm'],'turbine':w['turbine'],'origin':w['origin'],'lead_idx':lead,
          'pred':float(corrected[i,lead]),'label':float(data['label'][i,lead]+data['restore'][i,lead]),
          'mask':bool(data['mask'][i,lead]),'qkvo_pred':float(data['base'][i,lead]),'nwp':float(data['restore'][i,lead])})
    points=pd.DataFrame(rows)
    assert np.isfinite(points[['pred','qkvo_pred','nwp']].values).all()
    points.to_parquet(out/'points.parquet',index=False)
    result={}
    for method in ['pred','qkvo_pred','nwp']:
        frame=points.copy();frame['pred']=frame[method]
        result[method]=score(frame,sum(failures.values()),len(windows)+sum(failures.values()),'W_DIRECT')
    result.update(job=job,n_report_windows=len(windows),reload_max_abs=float(np.abs(corrected[:2]-replay).max()),failures=failures,
                  note='rolling hourly origins, 10-minute leads; each label lies inside fixed seven-day report period')
    (out/'summary.json').write_text(json.dumps(result,indent=2,default=str))


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--job',required=True);args=ap.parse_args()
    job=json.loads(Path(args.job).read_text())
    if job['kind']=='zero':
        out=ROOT/'runs'/job['id'];out.mkdir(parents=True,exist_ok=True)
        meta=json.loads((ROOT/'runs'/job['source']/'pipeline.json').read_text());evaluate(job,meta,out)
    else:train_pipeline(job)

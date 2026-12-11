"""Full-source K/P pretraining then D-day target adaptation of WindNetSP."""
import argparse, hashlib, json, os
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from coldstart import oct_cold as O
from october_supplement.model import WindNetSP
from october_supplement.dataset import SITE_ID, STATIC, ensure_target_first
from october_supplement.train_eval import apply_stats, farm_batches, to_batch

MANIFESTS=Path('/data2/zian/kp_runs/coldstart-24h-20261201/manifests')

def digest(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def initialize(state, source, target):
    model=WindNetSP(n_sites=20)
    model.load_state_dict(state,strict=True)
    # New turbine identities inherit the source mean, never an untrained row.
    src=[SITE_ID[t] for t in STATIC[source]['turbines']]
    dst=[SITE_ID[t] for t in STATIC[target]['turbines']]
    with torch.no_grad():model.station.weight[dst]=model.station.weight[src].mean(0)
    return model

def manifest(root,D,H,farm):
    dst=root/'manifests'/f'D{D}_H{H}';dst.mkdir(parents=True,exist_ok=True)
    # FULL uses every registered pre-report training window. The H144 label
    # purge is conservative for the shorter source horizons too.
    src=MANIFESTS/('DFULL_H144' if str(D)=='FULL' else f'D{D}_H{H}')
    groups={}
    for kind in ['train','select']:
        keys=[k for k in json.loads((src/f'{kind}_keys.json').read_text()) if k['farm']==farm]
        assert keys and all(k['farm']==farm for k in keys)
        (dst/f'{kind}_keys.json').write_text(json.dumps(keys));groups[kind]=keys
    tr_end=max(pd.Timestamp(k['origin'])+pd.Timedelta(minutes=10*H) for k in groups['train'])
    se_begin=min(pd.Timestamp(k['origin']) for k in groups['select'])
    assert tr_end<=se_begin and max(pd.Timestamp(k['origin'])+pd.Timedelta(minutes=10*H) for k in groups['select'])<=pd.Timestamp('2023-09-01',tz='UTC')
    if str(D)!='FULL':
        start=pd.Timestamp('2023-09-01',tz='UTC')-pd.Timedelta(days=int(D))
        assert min(pd.Timestamp(k['origin'])-pd.Timedelta(minutes=10*287) for k in groups['train']+groups['select'])>=start
    (dst/'transfer_manifest.json').write_text(json.dumps(dict(farm=farm,D=D,H=H,n_train=len(groups['train']),n_select=len(groups['select']),source=str(src),train_labels_end=str(tr_end),select_origins_begin=str(se_begin)),indent=2))
    return dst

@torch.no_grad()
def evaluate(root,D,H,farm,stats,model,tag):
    records=[ensure_target_first(r) for r in np.load(O.FIX1_VAL,allow_pickle=True)['records'] if r['farm']==farm]
    val=apply_stats(records,stats);rows=[];model.eval()
    for inds in farm_batches(val,range(len(val)),256):
        pred=model.predict_speed(to_batch(val,inds,'cuda')).cpu().numpy()
        assert np.isfinite(pred).all()
        for k,i in enumerate(inds):
            rec=val[i]
            rows.extend(dict(farm=farm,turbine=rec['turbine'],origin=pd.Timestamp(rec['origin']),lead_idx=j,pred=float(pred[k,j])) for j in range(H))
    df=pd.DataFrame(rows);ref=pd.read_parquet(O.FM_POINTS,columns=O.KEYS4+['label','mask'])
    ref=ref[(ref.farm==farm)&(ref.lead_idx<H)];ref['origin']=pd.to_datetime(ref.origin,utc=True)
    merged=ref.merge(df,on=O.KEYS4,how='left',validate='one_to_one')
    assert len(merged)==len(df)==len(ref) and merged.pred.notna().all()
    out=root/'eval'/f'{tag}__D{D}_H{H}';out.mkdir(parents=True,exist_ok=True)
    merged.to_parquet(out/'points.parquet',index=False)
    sc=O.score(merged,0,len(records),'W_DIRECT')
    (out/'score.json').write_text(json.dumps(sc,indent=2))
    return sc

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--source',required=True,choices=['Kelmarsh','Penmanshiel']);ap.add_argument('--target',required=True,choices=['Kelmarsh','Penmanshiel']);ap.add_argument('--D',required=True);ap.add_argument('--H',type=int,choices=[6,24,144],required=True);ap.add_argument('--root',required=True);ap.add_argument('--source-model');ap.add_argument('--smoke',action='store_true');a=ap.parse_args()
    assert a.source!=a.target and a.D in ['FULL','7','14','30','90']
    root=Path(a.root);root.mkdir(parents=True,exist_ok=True);out=root/'summary.json'
    if out.exists():raise FileExistsError(out)
    source_stage=a.D=='FULL';farm=a.source if source_stage else a.target
    path=manifest(root,a.D,a.H,farm);O.RUN_ROOT=root
    source_ck=None
    if not source_stage:
        assert a.source_model;source_ck=Path(a.source_model);ck=torch.load(source_ck,map_location='cpu',weights_only=False)
        source_meta=json.loads((source_ck.parents[2]/'summary.json').read_text());assert source_meta['source']==a.source and source_meta['H']==a.H and source_meta['stage']=='full_source'
        stats=json.loads((source_ck.parents[2]/'manifests'/f'DFULL_H{a.H}'/'stats.json').read_text())
        # Fixed source normalization preserves the complete source representation.
        (path/'stats.json').write_text(json.dumps(stats))
        O.WindNetSP=lambda **kwargs:initialize(ck['state_dict'],a.source,a.target)
    result=O.train_oct(a.D,a.H,smoke=a.smoke)
    model_path=root/'runs'/f'october_sp__D{a.D}_H{a.H}'/'model.pt'
    c=torch.load(model_path,map_location='cpu',weights_only=False);model=WindNetSP(n_sites=20).cuda();model.load_state_dict(c['state_dict'],strict=True)
    sc=None
    if not source_stage and not a.smoke:sc=evaluate(root,a.D,a.H,a.target,stats,model,'adapted')
    out.write_text(json.dumps(dict(stage='full_source' if source_stage else 'target_adapt',source=a.source,target=a.target,D=a.D,H=a.H,model=str(model_path),model_sha256=digest(model_path),source_checkpoint=str(source_ck) if source_ck else None,source_checkpoint_sha256=digest(source_ck) if source_ck else None,seed=42,source_normalization_fixed=True,result=result,score=sc,source_code_sha256=digest(__file__)),indent=2))

if __name__=='__main__':main()

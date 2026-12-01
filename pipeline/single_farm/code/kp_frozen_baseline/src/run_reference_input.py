"""Direct frozen power prediction with M + physical reference as one input."""
import argparse
import gc
import json
import time
from run_multivariate import MultivariateAdapter
from run_comparison import MODELS,parameter_hash,qcolumn
from prepare_multivariate import ROOT,OUT as M,sha,write_json
from prepare_reference_input import DEST
from physical_reference import from_known
import numpy as np
import pandas as pd
import torch
from filelock import FileLock


def probe(adapter,manifest):
    checks=[]
    for farm in ['Kelmarsh','Penmanshiel']:
        g=next(x for x in manifest['groups'] if x['farm']==farm and x['turbine']==2 and x['history_days']==7)
        with np.load(DEST/g['input_path']) as data:
            target,past,known=[data[k][:1] for k in ['histories','past','known']]
            pn,kn=data['past_names'].tolist(),data['known_names'].tolist()
            origin=pd.Timestamp(int(data['origins'][0]),unit='ns',tz='UTC')
        base=adapter.predict(target,past,known[:,:11],pn,kn[:11])
        saved=pd.read_parquet(M/adapter.name/f'{g["key"]}.parquet')
        original=saved[saved.origin.eq(origin)].sort_values('lead_step')[[qcolumn(q) for q in adapter.levels]].to_numpy()
        np.testing.assert_allclose(base[0],original,rtol=2e-4,atol=.01)
        actual=adapter.predict(target,past,known,pn,kn)
        fields={}
        for name in ['model','hub_height_m','rated_power_kw']:
            s=dict(g['physical_static'])
            s[name]=('MM82' if s[name]=='MM92' else 'MM92') if name=='model' else s[name]*(1.5 if name=='rated_power_kw' else 1.15)
            pref=from_known(known[:,:11],kn[:11],s).astype(np.float32)
            changed=known.copy();changed[:,-1,:]=pref
            response=adapter.predict(target,past,changed,pn,kn)
            point=adapter.levels.index(.5)
            fields[name]={'reference_input_max_change_kw':float(np.abs(changed[:,-1]-known[:,-1]).max()),
                'prediction_P50_max_change_kw':float(np.abs(actual[:,:,point]-response[:,:,point]).max()),
                'all_quantile_max_change_kw':float(np.abs(actual-response).max())}
        assert max(fields[n]['prediction_P50_max_change_kw'] for n in ['model','hub_height_m'])>1e-4, 'No observed static shape information in reference input'
        checks.append({'farm':farm,'turbine':2,'origin':str(origin),'history_days':7,
            'original_M_reproduced_max_abs':float(np.abs(base[0]-original).max()),'static_field_response':fields,
            'note':'Information-retention checks, not valid turbine counterfactuals, physical understanding or causal attribution. Pure scale can still vanish under normalization.'})
    return checks


def main():
    p=argparse.ArgumentParser();p.add_argument('--model',choices=MODELS,required=True)
    p.add_argument('--batch-size',type=int,default=16);p.add_argument('--threads',type=int,default=4)
    args=p.parse_args()
    torch.set_num_threads(args.threads);torch.manual_seed(42)
    torch.backends.fp32_precision='ieee';torch.backends.cuda.matmul.fp32_precision='ieee'
    assert torch.cuda.is_available()
    manifest=json.loads((DEST/'input_manifest.json').read_text(encoding='utf-8'))
    protocol=json.loads((DEST/'protocol.json').read_text(encoding='utf-8'))
    assert manifest['source_M_manifest_sha256']==sha(M/'input_manifest.json')
    assert protocol['physics']['residual_prediction'] is False
    directory=DEST/args.model;directory.mkdir(exist_ok=True)
    with FileLock(str(directory/'.worker.lock')):
        runtime_path=directory/'runtime.json'
        if runtime_path.exists():
            r=json.loads(runtime_path.read_text());assert r['groups_completed']==80
            assert r['protocol_sha256']==sha(DEST/'protocol.json')
            assert r['parameter_sha256_before']==r['parameter_sha256_after']
            for g in manifest['groups']:
                file=directory/f'{g["key"]}.parquet';receipt=json.loads(file.with_suffix('.json').read_text())
                assert receipt['input_sha256']==g['input_sha256'] and receipt['output_sha256']==sha(file)
            print(args.model+' completed files reverified',flush=True);return
        start=time.monotonic();adapter=MultivariateAdapter(args.model,args.batch_size,'cuda')
        before=parameter_hash(adapter.model)
        old=json.loads((M/args.model/'runtime.json').read_text())
        assert before==old['parameter_sha256_before']==old['parameter_sha256_after']
        checks=probe(adapter,manifest)
        write_json(directory/'input_response_check.json',{'checks':checks,'complete_M_plus_S':False,'residual_prediction':False})
        print(args.model+': M reproduction and physical-reference information checks passed',flush=True)
        complete=[];batch_check=None
        for g in manifest['groups']:
            file=directory/f'{g["key"]}.parquet';receipt=file.with_suffix('.json')
            if file.exists() and receipt.exists():
                r=json.loads(receipt.read_text())
                assert r['input_sha256']==g['input_sha256'] and r['output_sha256']==sha(file)
                assert r['parameter_sha256']==before
                complete.append(r);continue
            began=time.monotonic();source=DEST/g['input_path'];assert sha(source)==g['input_sha256']
            with np.load(source) as data:
                y,past,known,truth,origins=[data[k] for k in ['histories','past','known','actual','origins']]
                pn,kn=data['past_names'].tolist(),data['known_names'].tolist()
                assert known.shape[1]==12
                assert (data['future_weather_inits']+6*3600*10**9<=origins[:,None]).all()
            pieces=[]
            for i in range(0,len(origins),args.batch_size):
                value=adapter.predict(y[i:i+args.batch_size],past[i:i+args.batch_size],known[i:i+args.batch_size],pn,kn)
                if batch_check is None:
                    single=adapter.predict(y[:1],past[:1],known[:1],pn,kn)
                    np.testing.assert_allclose(single[0],value[0],rtol=2e-4,atol=.01)
                    batch_check=float(np.abs(single[0]-value[0]).max())
                pieces.append(value)
            predictions=np.concatenate(pieces);assert np.isfinite(predictions).all()
            issue=np.repeat(origins,144);step=np.tile(np.arange(1,145),len(origins))
            frame=pd.DataFrame({'origin':pd.to_datetime(issue,utc=True),
                'timestamp':pd.to_datetime(issue+step*600*10**9,utc=True),'lead_step':step,'actual':truth.ravel(),
                'reference_kw':known[:,-1,-144:].ravel(),
                **{qcolumn(q):predictions[:,:,j].ravel() for j,q in enumerate(adapter.levels)}})
            # The model already predicts actual power. Do NOT add reference_kw.
            tmp=file.with_suffix('.tmp.parquet');frame.to_parquet(tmp,index=False);tmp.replace(file)
            r={'key':g['key'],'input_sha256':g['input_sha256'],'M_input_sha256':g['M_input_sha256'],
                'output_sha256':sha(file),'parameter_sha256':before,'origins':len(origins),
                'seconds':time.monotonic()-began,'batch_size':args.batch_size,'device':'cuda'}
            write_json(receipt,r);complete.append(r)
            write_json(directory/'progress.json',{'model':args.model,'completed_groups':len(complete),
                'total_groups':80,'last_group':g['key'],'forecasts':sum(x['origins'] for x in complete)})
            if len(complete)%4==0:print(f'{args.model} {len(complete)}/80 {g["key"]} {r["seconds"]:.1f}s',flush=True)
        after=parameter_hash(adapter.model);assert before==after
        write_json(runtime_path,{'model':args.model,'group':'M+physical_reference','groups_completed':80,
            'forecasts':sum(x['origins'] for x in complete),'levels':adapter.levels,
            'parameters':sum(x.numel() for x in adapter.model.parameters()),
            'parameter_sha256_before':before,'parameter_sha256_after':after,'single_vs_batch_max_abs':batch_check,
            'protocol_sha256':sha(DEST/'protocol.json'),'input_manifest_sha256':sha(DEST/'input_manifest.json'),
            'batch_size':args.batch_size,'device':'cuda','numerics':'IEEE FP32, TF32 disabled',
            'fine_tuning':False,'residual_prediction':False,'final_output_adds_reference':False,
            'seconds':time.monotonic()-start})
        print('COMPLETE '+args.model,flush=True)
        del adapter;gc.collect();torch.cuda.empty_cache()


if __name__=='__main__':main()

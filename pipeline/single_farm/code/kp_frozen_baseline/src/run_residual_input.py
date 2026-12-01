"""Frozen signed-residual forecasts with explicit, auditable reference add-back."""
import argparse
import gc
import json
import time
from run_multivariate import MultivariateAdapter
from run_comparison import MODELS,parameter_hash,qcolumn
from prepare_multivariate import sha,write_json
from prepare_residual_input import DEST,DIRECT
import numpy as np
import pandas as pd
import torch
from filelock import FileLock


def probe(adapter,manifest):
    records=[]
    for farm in ['Kelmarsh','Penmanshiel']:
        g=next(x for x in manifest['groups'] if x['farm']==farm and x['turbine']==2 and x['history_days']==7)
        with np.load(DEST/g['input_path']) as data:
            y,power,past,known=[data[k][:adapter.batch_size] for k in ['histories','power_histories','past','known']]
            pn,kn=data['past_names'].tolist(),data['known_names'].tolist()
            origin=pd.Timestamp(int(data['origins'][0]),unit='ns',tz='UTC')
        adapter.allow_negative_target=False
        baseline=adapter.predict(power[:1],past[:1],known[:1],pn,kn)
        stored=pd.read_parquet(DIRECT/adapter.name/f'{g["key"]}.parquet')
        saved=stored[stored.origin.eq(origin)].sort_values('lead_step')[[qcolumn(q) for q in adapter.levels]].to_numpy()
        np.testing.assert_allclose(baseline[0],saved,rtol=2e-4,atol=.01)
        adapter.allow_negative_target=True
        single=adapter.predict(y[:1],past[:1],known[:1],pn,kn)
        batched=adapter.predict(y,past,known,pn,kn)
        np.testing.assert_allclose(single[0],batched[0],rtol=2e-4,atol=.01)
        negative=np.where(np.isnan(y[:1]),np.nan,-1000.).astype(np.float32)
        signed=adapter.predict(negative,past[:1],known[:1],pn,kn)
        assert (signed[:,:,adapter.levels.index(.5)]<0).all(), 'Signed targets must permit negative forecasts'
        records.append({'farm':farm,'origin':str(origin),'history_days':7,
            'original_direct_quantile_max_abs_error':float(np.abs(baseline[0]-saved).max()),
            'single_vs_batch_max_abs_error':float(np.abs(single[0]-batched[0]).max()),
            'negative_constant_check_max_P50':float(signed[:,:,adapter.levels.index(.5)].max()),
            'native_nonnegative_target_clipping_disabled':True})
    assert adapter.allow_negative_target
    return records


def main():
    p=argparse.ArgumentParser();p.add_argument('--model',choices=MODELS,required=True)
    p.add_argument('--batch-size',type=int,default=32);p.add_argument('--probe-only',action='store_true')
    args=p.parse_args();torch.set_num_threads(4);torch.manual_seed(42)
    torch.backends.fp32_precision='ieee';torch.backends.cuda.matmul.fp32_precision='ieee'
    assert torch.cuda.is_available()
    manifest=json.loads((DEST/'input_manifest.json').read_text(encoding='utf-8'))
    protocol=json.loads((DEST/'protocol.json').read_text(encoding='utf-8'))
    assert manifest['source_direct_manifest_sha256']==sha(DIRECT/'input_manifest.json')
    assert protocol['residual_prediction'] and protocol['final_output_adds_reference']
    folder=DEST/args.model;folder.mkdir(exist_ok=True)
    with FileLock(str(folder/'.worker.lock')):
        runtime=folder/'runtime.json'
        if runtime.exists() and not args.probe_only:
            r=json.loads(runtime.read_text());assert r['groups_completed']==80
            assert r['protocol_sha256']==sha(DEST/'protocol.json') and r['parameter_sha256_before']==r['parameter_sha256_after']
            for g in manifest['groups']:
                file=folder/f'{g["key"]}.parquet';receipt=json.loads(file.with_suffix('.json').read_text())
                assert receipt['output_sha256']==sha(file) and receipt['input_sha256']==g['input_sha256']
            print(args.model+' residual results already complete and reverified',flush=True);return
        started=time.monotonic();adapter=MultivariateAdapter(args.model,args.batch_size,'cuda',allow_negative_target=True)
        before=parameter_hash(adapter.model)
        old=json.loads((DIRECT/args.model/'runtime.json').read_text())
        assert before==old['parameter_sha256_before']==old['parameter_sha256_after']
        torch.cuda.reset_peak_memory_stats()
        checks=probe(adapter,manifest)
        details={'checks':checks,'batch_size':args.batch_size,'peak_allocated_MiB':torch.cuda.max_memory_allocated()/1024**2,
                 'peak_reserved_MiB':torch.cuda.max_memory_reserved()/1024**2,'parameter_sha256':before}
        write_json(folder/('preflight.json' if args.probe_only else 'support_check.json'),details)
        print(args.model+': direct reproduction, signed output, 7-day batch checks passed; '+json.dumps(details,ensure_ascii=False),flush=True)
        if args.probe_only:
            assert before==parameter_hash(adapter.model);return
        complete=[]
        for g in manifest['groups']:
            file=folder/f'{g["key"]}.parquet';receipt=file.with_suffix('.json')
            if file.exists() and receipt.exists():
                r=json.loads(receipt.read_text());assert r['output_sha256']==sha(file) and r['input_sha256']==g['input_sha256']
                assert r['parameter_sha256']==before
                complete.append(r);continue
            began=time.monotonic();source=DEST/g['input_path'];assert sha(source)==g['input_sha256']
            with np.load(source) as d:
                y,past,known,actual,origins=[d[k] for k in ['histories','past','known','actual','origins']]
                pn,kn=d['past_names'].tolist(),d['known_names'].tolist()
                assert (d['future_weather_inits']+6*3600*10**9<=origins[:,None]).all()
            values=[]
            for i in range(0,len(origins),args.batch_size):
                values.append(adapter.predict(y[i:i+args.batch_size],past[i:i+args.batch_size],known[i:i+args.batch_size],pn,kn))
            raw=np.concatenate(values);ref=known[:,-1,-144:].astype(np.float64)
            power=raw.astype(np.float64)+ref[:,:,None]
            assert np.isfinite(power).all()
            # Store raw residual quantiles alongside final power. Never clip either.
            issue=np.repeat(origins,144);step=np.tile(np.arange(1,145),len(origins))
            frame=pd.DataFrame({'origin':pd.to_datetime(issue,utc=True),
                'timestamp':pd.to_datetime(issue+step*600*10**9,utc=True),'lead_step':step,
                'actual':actual.ravel(),'reference_kw':ref.ravel(),
                **{qcolumn(q):power[:,:,j].ravel() for j,q in enumerate(adapter.levels)},
                **{'residual_'+qcolumn(q):raw[:,:,j].ravel() for j,q in enumerate(adapter.levels)}})
            tmp=file.with_suffix('.tmp.parquet');frame.to_parquet(tmp,index=False);tmp.replace(file)
            r={'key':g['key'],'input_sha256':g['input_sha256'],'direct_input_sha256':g['direct_input_sha256'],
                'output_sha256':sha(file),'parameter_sha256':before,'origins':len(origins),
                'seconds':time.monotonic()-began,'batch_size':args.batch_size,'device':'cuda',
                'signed_target':True,'final_add_reference':True,'final_clipping':False}
            write_json(receipt,r);complete.append(r)
            write_json(folder/'progress.json',{'model':args.model,'completed_groups':len(complete),'total_groups':80,
                'last_group':g['key'],'forecasts':sum(x['origins'] for x in complete)})
            if len(complete)%4==0:print(f'{args.model} {len(complete)}/80 {g["key"]} {r["seconds"]:.1f}s',flush=True)
        after=parameter_hash(adapter.model);assert before==after
        write_json(runtime,{'model':args.model,'group':'M+physical_residual','groups_completed':80,
            'forecasts':sum(x['origins'] for x in complete),'levels':adapter.levels,
            'parameters':sum(p.numel() for p in adapter.model.parameters()),
            'parameter_sha256_before':before,'parameter_sha256_after':after,
            'protocol_sha256':sha(DEST/'protocol.json'),'input_manifest_sha256':sha(DEST/'input_manifest.json'),
            'runner_source_sha256':sha(__import__('pathlib').Path(__file__)),
            'adapter_source_sha256':sha(__import__('pathlib').Path(__file__).with_name('run_multivariate.py')),
            'batch_size':args.batch_size,'batch_sizes_used':sorted({x['batch_size'] for x in complete}),
            'device':'cuda','numerics':'IEEE FP32 model; TF32 disabled; deterministic reference add-back in float64',
            'fine_tuning':False,'residual_prediction':True,'final_output_adds_reference':True,
            'native_nonnegative_target_clipping':False,'final_power_clipping':False,
            'seconds':time.monotonic()-started})
        print('COMPLETE residual '+args.model,flush=True)
        del adapter;gc.collect();torch.cuda.empty_cache()


if __name__=='__main__':main()

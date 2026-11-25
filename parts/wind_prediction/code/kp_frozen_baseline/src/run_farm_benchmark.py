"""Extend the fixed seasonal U-group comparison to every cleaned turbine."""
import argparse
import gc
import hashlib
import json
import platform
import shutil
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from run_comparison import ROOT, MODELS, COHORTS, Adapter, parameter_hash, qcolumn

OUT = ROOT/'outputs/all_turbines_seasonal_v1'
INPUTS = OUT/'inputs'

def sha256(path):
    digest=hashlib.sha256()
    with path.open('rb') as source:
        while block:=source.read(1024*1024):
            digest.update(block)
    return digest.hexdigest()

def write_json(path,value):
    temp=path.with_suffix(path.suffix+'.tmp')
    temp.write_text(json.dumps(value,indent=2),encoding='utf-8')
    temp.replace(path)

def prepare():
    OUT.mkdir(parents=True,exist_ok=True)
    INPUTS.mkdir(exist_ok=True)
    source_protocol=json.loads((ROOT/'outputs/comparison_seasonal_v1/protocol.json').read_text())
    farms={farm:sorted(int(p.stem[2:4]) for p in (ROOT/f'data/clean/{farm}').glob('WT??_2023.parquet'))
           for farm in ['Kelmarsh','Penmanshiel']}
    assert len(farms['Kelmarsh'])==6 and len(farms['Penmanshiel'])==14
    protocol={**source_protocol,'cohort':'all_turbines_seasonal_v1','turbines':farms,
              'selection':'All 20 cleaned turbines; same February/May/August/November 8th dates as the previous seasonal cohort',
              'farm_aggregation':'Score each turbine first, then arithmetic mean of turbine metrics within each farm; farms reported separately',
              'limitation':'All turbines, four fixed calendar days only; not a full-year evaluation; no weather/static inputs',
              'reuse':'WT01 seasonal predictions may be reused only after input, truth, model and settings checks'}
    if (OUT/'protocol.json').exists():
        assert json.loads((OUT/'protocol.json').read_text())==protocol
    else:
        write_json(OUT/'protocol.json',protocol)
    origins=pd.DatetimeIndex([t for date in COHORTS['seasonal'] for t in pd.date_range(date,periods=24,freq='h',tz='UTC',unit='ns')]).as_unit('ns')
    existing_manifest=OUT/'input_manifest.json'
    cached_unit=json.loads(existing_manifest.read_text()).get('origin_storage_unit') if existing_manifest.exists() else None
    assert cached_unit=='ns' or not list(OUT.glob('*/progress.json')), 'Do not migrate input schema after inference starts'
    groups,failures,sources=[],[],[]
    for farm,turbines in farms.items():
        for turbine in turbines:
            source=ROOT/f'data/clean/{farm}/WT{turbine:02d}_2023.parquet'
            frame=pd.read_parquet(source)
            frame.index=frame.index.as_unit('ns')
            assert frame.index.is_unique and frame.index.is_monotonic_increasing
            step=600*10**9
            assert np.all(np.diff(frame.index.asi8)==step), 'Source must retain the complete regular grid'
            positions=frame.index.get_indexer(origins)
            assert (positions>=1007).all() and (positions+144<len(frame)).all()
            np.testing.assert_array_equal(frame.index.take(positions).asi8,origins.asi8)
            sources.append({'farm':farm,'turbine':turbine,'path':str(source),'sha256':sha256(source)})
            for target in protocol['targets']:
                values=frame[target].to_numpy()
                windows={d:values[positions[:,None]-np.arange(144*d-1,-1,-1)[None,:]].astype(np.float32)
                         for d in protocol['history_days']}
                eligible=np.logical_and.reduce([np.isfinite(w).any(axis=1) for w in windows.values()])
                for origin in origins[~eligible]:
                    failures.append({'farm':farm,'turbine':turbine,'target':target,'origin':str(origin),'reason':'all-missing history'})
                selected=origins[eligible]
                truth=values[positions[eligible,None]+np.arange(1,145)[None,:]]
                for days in protocol['history_days']:
                    key=f'{farm}_WT{turbine:02d}_{target}_{days}d'
                    histories=windows[days][eligible]
                    file=INPUTS/f'{key}.npz'
                    save_input=not file.exists()
                    if file.exists():
                        with np.load(file) as old:
                            if cached_unit is None and np.array_equal(old['origins']*1000,selected.asi8):
                                save_input=True
                            else:
                                np.testing.assert_array_equal(old['origins'],selected.asi8)
                            np.testing.assert_array_equal(old['histories'],histories)
                            np.testing.assert_array_equal(old['actual'],truth)
                    if save_input:
                        np.savez_compressed(file,origins=selected.asi8,histories=histories,actual=truth)
                    groups.append({'key':key,'farm':farm,'turbine':turbine,'target':target,'history_days':days,
                                   'origins':len(selected),'input_file':file.name,'input_sha256':sha256(file),
                                   'windows_with_missing':int(np.isnan(histories).any(axis=1).sum()),
                                   'missing_input_values':int(np.isnan(histories).sum()),
                                   'valid_target_points':int(np.isfinite(truth).sum())})
            print(f'Prepared {farm} WT{turbine:02d}',flush=True)
    write_json(OUT/'input_manifest.json',{'origin_storage_unit':'ns','sources':sources,'groups':groups,'eligibility_failures':failures,
                                        'planned_origins_per_group':len(origins),'protocol_sha256':sha256(OUT/'protocol.json')})
    print(json.dumps({'prepared_groups':len(groups),'turbines':20,'ineligible_origins':len(failures),
                      'forecasts_per_model':sum(x['origins'] for x in groups)}),flush=True)

def records(group,origins,actual,input_missing,predictions,levels,name):
    n=len(origins)
    frame=pd.DataFrame({'farm':group['farm'],'turbine':group['turbine'],'target':group['target'],
                        'history_days':group['history_days'],'model':name,
                        'origin':pd.to_datetime(np.repeat(origins,144),utc=True),
                        'timestamp':pd.to_datetime((origins[:,None]+np.arange(1,145)[None,:]*600*10**9).ravel(),utc=True),
                        'lead_step':np.tile(np.arange(1,145),n),'actual':actual.ravel(),
                        'input_missing':np.repeat(input_missing,144)})
    for i,q in enumerate(levels):
        frame[qcolumn(q)]=predictions[:,:,i].ravel()
    return frame

def gpu_reference_check(adapter,name):
    checks=[]
    for target,days in [('wind_speed',1),('power_kw',7)]:
        with np.load(INPUTS/f'Kelmarsh_WT01_{target}_{days}d.npz') as source:
            inputs=[x for x in source['histories'][:2]]
            origins=pd.to_datetime(source['origins'][:2],unit='ns',utc=True)
        prior=pd.read_parquet(ROOT/f'outputs/comparison_seasonal_v1/{name}/Kelmarsh_{target}_{days}d.parquet')
        prior=prior[prior.origin.isin(origins)].sort_values(['origin','lead_step'])
        cpu=prior[[qcolumn(q) for q in adapter.levels]].to_numpy().reshape(2,144,len(adapter.levels))
        gpu=adapter.predict(inputs)
        np.testing.assert_allclose(gpu,cpu,rtol=2e-4,atol=.01)
        checks.append({'target':target,'history_days':days,'max_abs':float(np.abs(gpu-cpu).max()),'rtol':2e-4,'atol':.01})
    return checks

def run(name,batch_size,threads,device='cpu'):
    manifest=json.loads((OUT/'input_manifest.json').read_text())
    assert manifest['origin_storage_unit']=='ns'
    assert manifest['protocol_sha256']==sha256(OUT/'protocol.json')
    dest=OUT/name
    dest.mkdir(exist_ok=True)
    if (dest/'runtime.json').exists():
        previous=json.loads((dest/'runtime.json').read_text())
        assert previous['input_manifest_sha256']==sha256(OUT/'input_manifest.json'), 'Input changed; use a new benchmark output version'
        if len(previous['groups'])==len(manifest['groups']) and all((dest/f"{g['key']}.parquet").exists() for g in manifest['groups']):
            print(f'Cached complete {name}',flush=True)
            return
    print(f'Loading {name} for 20-turbine comparison',flush=True)
    adapter=Adapter(name,batch_size,device=device)
    before=parameter_hash(adapter.model)
    metadata={'name':name,'parameters':sum(p.numel() for p in adapter.model.parameters()),
              'device':device,'threads':threads,'batch_size':batch_size,'torch':torch.__version__,
              'python':platform.python_version(),'levels':adapter.levels,
              'official_inference_options':adapter.options,'parameter_sha256_before':before,
              'input_manifest_sha256':sha256(OUT/'input_manifest.json'),'groups':[]}
    oldbase=ROOT/f'outputs/comparison_seasonal_v1/{name}'
    oldruntime=json.loads((oldbase/'runtime.json').read_text())
    assert oldruntime['parameter_sha256_before']==before
    assert {k:v for k,v in oldruntime['official_inference_options'].items() if k!='batch_size'}=={k:v for k,v in adapter.options.items() if k!='batch_size'}
    if device.startswith('cuda'):
        metadata['gpu_name']=torch.cuda.get_device_name()
        metadata['cpu_gpu_reference_checks']=gpu_reference_check(adapter,name)
        print(f'{name}: CPU/GPU reference checks passed',flush=True)
    for i,group in enumerate(manifest['groups'],1):
        file=dest/f"{group['key']}.parquet"
        receipt=dest/f"{group['key']}.json"
        input_file=INPUTS/group['input_file']
        assert sha256(input_file)==group['input_sha256']
        if file.exists() and receipt.exists():
            state=json.loads(receipt.read_text())
            assert state['input_sha256']==group['input_sha256'] and state['parameter_sha256']==before
            assert state['output_sha256']==sha256(file)
            state.setdefault('device','cpu')
            state.setdefault('batch_size',8 if state.get('reused_WT01') else 16)
            metadata['groups'].append(state)
            continue
        with np.load(input_file) as source:
            histories=source['histories'];origins=source['origins'];actual=source['actual']
        missing=np.isnan(histories).sum(axis=1)
        start=time.perf_counter()
        reused=False
        if group['turbine']==1:
            old=oldbase/f"{group['farm']}_{group['target']}_{group['history_days']}d.parquet"
            prior=pd.read_parquet(old)
            np.testing.assert_array_equal(pd.DatetimeIndex(prior.origin.drop_duplicates()).as_unit('ns').asi8,origins)
            np.testing.assert_array_equal(prior.actual.to_numpy(),actual.ravel())
            np.testing.assert_array_equal(prior.input_missing.to_numpy(),np.repeat(missing,144))
            shutil.copyfile(old,file)
            reused=True
            crossing=int((np.diff(prior[[qcolumn(q) for q in adapter.levels]].to_numpy(),axis=-1)<-1e-4).any(axis=-1).sum())
        elif len(origins):
            predictions=adapter.predict([x for x in histories])
            if not metadata.get('single_vs_batch_checked'):
                single=adapter.predict([histories[0]])[0]
                np.testing.assert_allclose(single,predictions[0],rtol=2e-4,atol=.01)
                metadata['single_vs_batch_checked']=True
                metadata['single_vs_batch_max_abs']=float(np.max(np.abs(single-predictions[0])))
            frame=records(group,origins,actual,missing,predictions,adapter.levels,name)
            temporary=file.with_suffix('.tmp.parquet')
            frame.to_parquet(temporary,index=False)
            temporary.replace(file)
            crossing=int((np.diff(predictions,axis=-1)<-1e-4).any(axis=-1).sum())
        else:
            raise ValueError(f'No usable inputs for {group["key"]}; review common evaluation eligibility')
        state={**group,'reused_WT01':reused,'inference_seconds':0.0 if reused else time.perf_counter()-start,
               'quantile_crossing_steps':crossing,'parameter_sha256':before,'output_sha256':sha256(file),
               'device':'cpu' if reused else device,'batch_size':8 if reused else batch_size}
        write_json(receipt,state)
        metadata['groups'].append(state)
        write_json(dest/'progress.json',{'model':name,'completed_groups':len(metadata['groups']),
                                       'total_groups':len(manifest['groups']),'last_group':group['key']})
        print(f'{name} {i}/{len(manifest["groups"])} {group["key"]}: {len(origins)} forecasts'+(' [reused]' if reused else f' {state["inference_seconds"]:.1f}s'),flush=True)
    metadata['parameter_sha256_after']=parameter_hash(adapter.model)
    assert before==metadata['parameter_sha256_after']
    metadata['weights_unchanged']=True
    metadata['devices_used']=sorted({g.get('device','cpu') for g in metadata['groups']})
    write_json(dest/'runtime.json',metadata)
    print(f'Complete {name}',flush=True)
    del adapter
    gc.collect()
    if device.startswith('cuda'):
        torch.cuda.empty_cache()

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--prepare',action='store_true')
    parser.add_argument('--model',action='append',choices=MODELS)
    parser.add_argument('--batch-size',type=int,default=8)
    parser.add_argument('--threads',type=int,default=6)
    parser.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    args=parser.parse_args()
    torch.set_num_threads(args.threads)
    torch.manual_seed(42)
    if args.device=='cuda':
        assert torch.cuda.is_available(), 'Use the isolated CUDA environment'
        if hasattr(torch.backends,'fp32_precision'):
            torch.backends.fp32_precision='ieee'
            torch.backends.cuda.matmul.fp32_precision='ieee'
        else:
            torch.backends.cuda.matmul.allow_tf32=False
    if args.prepare:
        prepare()
    for name in args.model or []:
        run(name,args.batch_size,args.threads,args.device)

if __name__=='__main__':
    main()

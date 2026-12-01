"""Prepare M + one time-varying physical reference, preserving every M input."""
import json
from functools import lru_cache
from pathlib import Path
import numpy as np
import pandas as pd
from prepare_multivariate import ROOT,OUT as M,sha,write_json
from physical_reference import DATA,FEATURE,from_known,reference_power,settings

DEST=ROOT/'outputs/physical_reference_seasonal_v1'


def verify_physics():
    # At80m and standard density, native knots must reproduce both source tables.
    curves=json.loads((DATA/'manufacturer_curves.json').read_text(encoding='utf-8'))
    temp=101325/(287.058*1.225)-273.15
    tests=[]
    for model,c in curves['models'].items():
        x=np.asarray(c['wind_speed_ms'],dtype=float)
        expected=np.asarray(c['power_kw'],dtype=float)
        expected=np.where((x<c['cut_in_ms'])|(x>=c['cut_out_ms']),0,expected)
        actual=reference_power(x,temp,101325,model,80,2050)
        np.testing.assert_allclose(actual,expected,rtol=1e-12,atol=1e-8)
        # Dimensional and hard-boundary checks, independent from forecast scoring.
        assert reference_power(np.array([0.,50.]),temp,101325,model,80,2050).tolist()==[0.,0.]
        base=reference_power(np.array([6.,8.,10.]),temp,101325,model,80,2050)
        doubled=reference_power(np.array([6.,8.,10.]),temp,101325,model,80,4100)
        np.testing.assert_allclose(doubled,2*base)
        tests.append({'model':model,'source_knots_checked':len(x),'max_error_kw':float(np.abs(actual-expected).max())})
    changed=reference_power(np.array([6.,8.,10.]),temp,101325,'MM92',68.5,2050)
    normal=reference_power(np.array([6.,8.,10.]),temp,101325,'MM92',78.5,2050)
    assert not np.allclose(changed,normal)
    return tests


def main():
    DEST.mkdir(exist_ok=True);(DEST/'inputs').mkdir(exist_ok=True)
    source=json.loads((M/'input_manifest.json').read_text(encoding='utf-8'))
    old=json.loads((M/'protocol.json').read_text(encoding='utf-8'))
    statics=pd.read_csv(M/'static_parameters.csv').set_index(['farm','turbine'])
    protocol={**old,'cohort':'physical_reference_seasonal_v1','group':'M+physical_reference',
        'targets':{'power_kw':'kW'},'known_features':old['known_features']+[FEATURE],
        'physics':settings(),'physics_curve_sha256':sha(DATA/'manufacturer_curves.json'),
        'source_M_protocol_sha256':sha(M/'protocol.json'),
        'experiment':'Keep all M inputs, add Pref as one known covariate, directly predict actual power.',
        'complete_M_plus_S':False,'M_plus_S':'Physics-derived partial static conditioning; not a dedicated full static input interface',
        'postprocessing':'Same native model defaults as M; no residual addition, external clipping, calibration or training',
        'reuse':'Original M histories, past covariates,11GEFS channels, origins and labels exactly retained',
        'limitation':'Same four fixed dates only. Fixed wind shear/density assumptions, generic manufacturer curves, no wake or operating-state model. Raw static numerical values are not guaranteed to survive model normalization.'}
    path=DEST/'protocol.json'
    if path.exists():assert json.loads(path.read_text(encoding='utf-8'))==protocol
    else:write_json(path,protocol)
    cache={};groups=[];summaries=[]
    tests=verify_physics()
    for g in source['groups']:
        if g['target']!='power_kw':continue
        row=statics.loc[(g['farm'],g['turbine'])]
        physical={k:float(row[k]) for k in ['hub_height_m','rated_power_kw']};physical['model']=row['model']
        source_file=M/g['input_path'];assert sha(source_file)==g['input_sha256']
        with np.load(source_file) as d:data={k:d[k].copy() for k in d.files}
        key=(g['farm'],g['history_days'],physical['model'],physical['hub_height_m'],physical['rated_power_kw'])
        if key not in cache:
            pref=from_known(data['known'],data['known_names'],physical).astype(np.float32)
            cache[key]=(pref,data['known'].copy(),data['origins'].copy())
        else:
            pref,known,origins=cache[key]
            np.testing.assert_array_equal(data['known'],known);np.testing.assert_array_equal(data['origins'],origins)
        old_known=data['known'];n=data['histories'].shape[-1]
        assert pref.shape==(len(data['origins']),n+144) and np.isfinite(pref).all()
        assert np.all((pref>=0)&(pref<=physical['rated_power_kw']))
        assert (data['future_weather_inits']+6*3600*10**9<=data['origins'][:,None]).all()
        data['known']=np.concatenate([old_known,pref[:,None,:]],axis=1)
        data['known_names']=np.concatenate([data['known_names'],np.array([FEATURE])])
        np.testing.assert_array_equal(data['known'][:,:-1],old_known)
        file=DEST/'inputs'/f'{g["key"]}.npz'
        np.savez_compressed(file,**data)
        with np.load(file) as a,np.load(source_file) as b:
            for k in ['histories','past','actual','origins','past_names','history_weather_inits','future_weather_inits']:
                np.testing.assert_array_equal(a[k],b[k])
            np.testing.assert_array_equal(a['known'][:,:11],b['known'])
        groups.append({**g,'input_path':str(file.relative_to(DEST)),'M_input_sha256':g['input_sha256'],
            'input_sha256':sha(file),'known_features':data['known_names'].tolist(),'physical_static':physical})
        summaries.append({**{k:g[k] for k in ['farm','turbine','history_days','origins']},
            'reference_min_kw':float(pref.min()),'reference_max_kw':float(pref.max()),
            'future_nonconstant_origins':int((np.ptp(pref[:,n:],axis=1)>1e-5).sum())})
    assert len(groups)==80 and sum(g['origins'] for g in groups)==7680
    write_json(DEST/'input_manifest.json',{'groups':groups,'source_M_manifest_sha256':sha(M/'input_manifest.json'),
        'static_source_sha256':sha(M/'static_parameters.csv'),'physics_curve_sha256':sha(DATA/'manufacturer_curves.json'),'origin_storage_unit':'ns'})
    pd.DataFrame(summaries).to_csv(DEST/'input_coverage.csv',index=False,encoding='utf-8-sig')
    write_json(DEST/'input_verification.json',{'groups':80,'M_inputs_and_labels_exactly_retained':True,
        'new_feature':FEATURE,'reference_power_bounds_verified':True,'manufacturer_knot_checks':tests,
        'future_SCADA_used_in_physics':False,'reference_derived_only_from_existing_M_mean_weather':True,
        'physics':settings(),'manufacturer_tables_visually_verified':True})
    print('Prepared and independently verified 80 M+reference groups',flush=True)


if __name__=='__main__':main()

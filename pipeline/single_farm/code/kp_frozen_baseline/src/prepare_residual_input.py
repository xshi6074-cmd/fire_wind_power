"""Transform only the target history into signed forecast-reference residuals."""
import json
import numpy as np
import pandas as pd
from prepare_multivariate import ROOT, sha, write_json

DIRECT=ROOT/'outputs/physical_reference_seasonal_v1'
DEST=ROOT/'outputs/physical_residual_seasonal_v1'


def main():
    DEST.mkdir(exist_ok=True);(DEST/'inputs').mkdir(exist_ok=True)
    old=json.loads((DIRECT/'protocol.json').read_text(encoding='utf-8'))
    source=json.loads((DIRECT/'input_manifest.json').read_text(encoding='utf-8'))
    protocol={**old,'cohort':'physical_residual_seasonal_v1','group':'M+physical_residual',
        'model_target':'power_residual_kw = actual_power_kw - physical_reference_power_kw',
        'reported_target':'actual_power_kw','residual_prediction':True,'final_output_adds_reference':True,
        'physics':{**old['physics'],'residual_prediction':True,'final_output_adds_reference':True},
        'source_direct_protocol_sha256':sha(DIRECT/'protocol.json'),
        'experiment':'Replace target history by actual power minus historical Pref; retain identical weather and Pref; add future Pref to every residual quantile.',
        'reuse':'Same direct-group past/known covariates, origins, actual power labels and physical reference. Original power history kept for audit only, not an extra native input channel.',
        'postprocessing':'Disable native nonnegative target clipping; add Pref in float64 to signed residual quantiles. No final power clipping, calibration or training.',
        'historical_residual':'Historical Pref from causal archived forecast available at each historical timestamp; no future observed weather or power.',
        'complete_M_plus_S':False,
        'limitation':old['limitation']+' Residual representation and signed-output flags differ from direct prediction; not a fine-tuned model.'}
    if (DEST/'protocol.json').exists():assert json.loads((DEST/'protocol.json').read_text(encoding='utf-8'))==protocol
    else:write_json(DEST/'protocol.json',protocol)
    groups=[];checks=[]
    for g in source['groups']:
        path=DIRECT/g['input_path'];assert sha(path)==g['input_sha256']
        with np.load(path) as f:d={k:f[k].copy() for k in f.files}
        n=d['histories'].shape[-1];original=d['histories'].copy();pref=d['known'][:,-1,:n]
        residual=(original.astype(np.float64)-pref.astype(np.float64)).astype(np.float32)
        np.testing.assert_array_equal(np.isnan(original),np.isnan(residual))
        err=np.abs(residual.astype(np.float64)+pref.astype(np.float64)-original.astype(np.float64))
        assert np.nanmax(err)<.001
        d['power_histories']=original;d['histories']=residual
        d['actual_residual']=d['actual'].astype(np.float64)-d['known'][:,-1,-144:].astype(np.float64)
        file=DEST/'inputs'/f'{g["key"]}.npz';np.savez_compressed(file,**d)
        with np.load(file) as a,np.load(path) as b:
            for k in ['past','known','actual','origins','past_names','known_names','history_weather_inits','future_weather_inits']:
                np.testing.assert_array_equal(a[k],b[k])
            np.testing.assert_array_equal(a['power_histories'],b['histories'])
        groups.append({**g,'direct_input_sha256':g['input_sha256'],'input_path':str(file.relative_to(DEST)),
            'input_sha256':sha(file),'model_target':'power_residual_kw'})
        observed=residual[np.isfinite(residual)]
        checks.append({'key':g['key'],'max_power_history_reconstruction_error_kw':float(np.nanmax(err)),
                       'negative_residual_fraction':float((observed<0).mean()),'min_residual_kw':float(observed.min()),
                       'max_residual_kw':float(observed.max())})
    assert len(groups)==80 and sum(g['origins'] for g in groups)==7680
    write_json(DEST/'input_manifest.json',{'groups':groups,'source_direct_manifest_sha256':sha(DIRECT/'input_manifest.json'),
        'source_direct_protocol_sha256':sha(DIRECT/'protocol.json'),'origin_storage_unit':'ns'})
    pd.DataFrame(checks).to_csv(DEST/'input_checks.csv',index=False,encoding='utf-8-sig')
    write_json(DEST/'input_verification.json',{'groups':80,'same_covariates_origins_power_labels_and_reference':True,
        'residual_history_only_from_past_power_and_available_reference':True,'same_missing_history_mask':True,
        'max_power_history_reconstruction_error_kw':max(x['max_power_history_reconstruction_error_kw'] for x in checks),
        'residuals_not_clipped':True,'complete_M_plus_S':False})
    print('Prepared and verified 80 signed residual groups',flush=True)


if __name__=='__main__':main()

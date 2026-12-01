"""Audit whether constant physical parameters survive the selected native interfaces."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from run_multivariate import MultivariateAdapter
from run_comparison import MODELS,parameter_hash
from prepare_multivariate import OUT,write_json
import pandas as pd
import numpy as np
import torch

torch.set_num_threads(4)
torch.backends.fp32_precision='ieee'
torch.backends.cuda.matmul.fp32_precision='ieee'
table=pd.read_csv(OUT/'static_parameters.csv')
names=['rated_power_kw','hub_height_m','rotor_diameter_m','latitude','longitude','model_is_MM92']
checks=[]
for model in MODELS:
    adapter=MultivariateAdapter(model,1,'cuda')
    before=parameter_hash(adapter.model)
    for farm in ['Kelmarsh','Penmanshiel']:
        row=table[(table.farm==farm)&table.turbine.eq(2)].iloc[0]
        values=[row.rated_power_kw,row.hub_height_m,row.rotor_diameter_m,row.latitude,row.longitude,float(row.model=='MM92')]
        with np.load(OUT/'inputs'/f'{farm}_WT02_power_kw_7d.npz') as a:
            y,past,known=[a[k][:1] for k in ['histories','past','known']]
            pn,kn=a['past_names'].tolist(),a['known_names'].tolist()
            static=np.broadcast_to(np.asarray(values,dtype=np.float32)[None,:,None],(1,6,known.shape[-1])).copy()
            base=adapter.predict(y,past,np.concatenate([known,static],axis=1),pn,kn+names)
            point=adapter.levels.index(.5)
            deltas={}
            for j,name in enumerate(names[:3]):
                altered=static.copy();altered[:,j]*=2
                changed=adapter.predict(y,past,np.concatenate([known,altered],axis=1),pn,kn+names)
                deltas[name]=float(np.abs(base-changed).max())
            altered=static.copy();altered[:,-1]=1-altered[:,-1]
            changed=adapter.predict(y,past,np.concatenate([known,altered],axis=1),pn,kn+names)
            checks.append({'model':model,'farm':farm,'turbine':2,'history_days':7,
                           'origin':'2023-02-08T00:00Z','numeric_parameter_x2_all_quantile_max_abs':deltas,
                           'machine_binary_flip_P50_max_abs':float(np.abs(base[:,:,point]-changed[:,:,point]).max()),
                           'machine_binary_flip_all_quantile_max_abs':float(np.abs(base-changed).max()),
                           'precision':'IEEE FP32','same_number_of_channels':True,
                           'note':'Input-retention diagnostic only; not forecast accuracy, causal attribution, or valid turbine counterfactuals'})
    assert before==parameter_hash(adapter.model)
    print(model,checks[-2:],flush=True)
    del adapter
    torch.cuda.empty_cache()
write_json(OUT/'static_information_check.json',{'checks':checks,'weights_unchanged':True,
           'physical_parameter_fields':['rated_power_kw','hub_height_m','rotor_diameter_m'],
           'normalization_issue':'Constant numeric rows are centered per variable before the model; differences in constant physical values can be erased.',
           'scope':'Two examples per selected checkpoint; combine with pinned implementation review, not a universal claim about all possible encodings'})

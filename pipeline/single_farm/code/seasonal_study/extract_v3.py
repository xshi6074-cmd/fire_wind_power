from pathlib import Path
import json,sys,os
os.environ['CUDA_VISIBLE_DEVICES']=''
import power_collect as pc
from coldstart.power_route import fit_power_map,apply_map
import numpy as np,pandas as pd
root=Path.cwd()
ext=root.parent/'wind-extensions-20261203'
ref=root.parent/'fm-finetune-20261126-share3/full_eval/points/frozen__W_NWP_ERROR__chronos2.parquet'
def dump(file,data):
 Path(file+'.json').write_text(json.dumps(data,allow_nan=False))
def mse(a):return float(np.sqrt(np.mean(np.square(a))))
def powertruth(t,orig,lead):
 s=pc.MAKER.scada(t)
 valid=orig.astype('datetime64[ns, UTC]').astype('int64').to_numpy()+(lead.to_numpy().astype('int64')+1)*pc.STEP_NS
 ix=np.searchsorted(s['ns'],valid)
 assert np.array_equal(s['ns'][ix],valid)
 return s['power'][ix]
def recover():
 rows={}
 for fo in sorted(root.glob('runs/Penmanshiel_*')):
  if not (fo/'summary.json').exists() or not any(k in fo.name for k in ['_spring_D','_autumn_']):continue
  j=json.loads((fo/'summary.json').read_text())['job']
  mapping={}
  if (fo/'power_mapping.json').exists():mapping=json.loads((fo/'power_mapping.json').read_text())
  else:
   a=pd.Timestamp(j['fit_start']);b=(pd.Timestamp(j['fit_end'])-pd.Timedelta(minutes=10*(j['H']+1))-pd.Timedelta(days=1)).ceil('h')
   for t in pc.STATIC['Penmanshiel']['turbines']:
    s=pc.MAKER.scada(t);w=s['wind'];y=s['power']
    ok=(s['ns']>=a.value)&(s['ns']<b.value)&np.isfinite(w)&np.isfinite(y)&(w>=0)&(y>=0)
    if ok.sum()<100:
     observed=y[(s['ns']>=a.value)&(s['ns']<b.value)&np.isfinite(y)]
     assert t.endswith('_10') and len(observed)>0 and observed.max()<=0
     mapping[t]={'x':[0.,30.],'y':[0.,0.]}
     continue
    c=pd.Series(y[ok]).groupby(np.clip((w[ok]/.5).astype(int),0,60)).median()
    mapping[t]={'x':c.index.to_numpy()*.5+.25,'y':c.to_numpy()}
  p=pd.read_parquet(fo/'points.parquet')
  keys=['origin','lead_idx'];g=p.groupby(keys)
  assert g.nwp.nunique().max()==1
  u=g.nwp.first();truth=[];available=[];vals={k:[] for k in ['nwp','pred','qkvo_pred']}
  wm={k:[] for k in vals};wind_n=0;model_n=0
  for t,curve in sorted(mapping.items()):
   obs=u.reset_index();truth.append(powertruth(t,obs.origin,obs.lead_idx))
   sub=p[p.turbine==t].set_index(keys).reindex(u.index)
   available.append(sub.pred.notna().values)
   sc=pc.MAKER.scada(t)
   valid=obs.origin.astype('datetime64[ns, UTC]').astype('int64').to_numpy()+(obs.lead_idx.to_numpy().astype('int64')+1)*pc.STEP_NS
   ix=np.searchsorted(sc['ns'],valid);livewind=sc['wind_valid'][ix]&np.isfinite(sc['wind'][ix])
   wind_n+=int(livewind.sum());model_n+=int((livewind&available[-1]).sum())
   for k in vals:
    wm[k].append(mse((sub[k].fillna(u).values-sc['wind'][ix])[livewind]))
   for k in vals:vals[k].append(apply_map(curve,sub[k].fillna(u).values))
  available=np.array(available);truth=np.array(truth)
  live=np.isfinite(truth)
  good=live.any(0)
  common=available&live;use=common.any(0)
  rec={'machines':len(mapping),'n':int(good.sum()),'min':int(available[:,good].sum(0).min()),'max':int(available[:,good].sum(0).max()),'coverage':float(available[:,good].mean()),'common_n':int(use.sum())}
  rec.update(coverage=float(common.sum()/live.sum()),valid_units=int(live.sum()),min_obs=int(live[:,good].sum(0).min()),max_obs=int(live[:,good].sum(0).max()),full_n=int(live.all(0).sum()))
  rec.update(wind_n=wind_n,wind_model_n=model_n,**{'wind_'+k:float(np.mean(v)) for k,v in wm.items()})
  for k,v in vals.items():
   err=np.array(v)-truth
   rec[k]=mse(np.where(live,err,0).sum(0)[good])
   rec['full_'+k]=mse(err[:,live.all(0)].sum(0))
   rec['common_'+k]=mse(np.where(common,err,0).sum(0)[use])
  rows[fo.name]=rec
 print(len(rows),list(rows.items())[:1],flush=True);dump('recovered_v3',rows)
def demo():
 out={};keys=['turbine','origin','lead_idx']
 for f,meta in pc.STATIC.items():
  ts=meta['turbines'];t=ts[0]
  sc=pc.MAKER.scada(t)
  frames={};scores={};curves={}
  for h in [144,24,6]:
   def read(path,cols):
    return pd.read_parquet(path,columns=keys+cols,filters=[('lead_idx','<',h),('farm','=',f)]).set_index(keys)
   base=read(ref,['restore','label_restored','mask']).rename(columns={'restore':'nwp','label_restored':'truth'})
   assert base.index.is_unique
   for d in [14,30]:
    folders={m:ext/'runs'/f'D{d}_N1_H{h}_{m}' for m in ['center','grid_summary','members','center_field','grid','both']}
    if h==144:folders['recursive']=ext/'runs'/f'D{d}_N2_H144_recursive_correction'
    a=base.copy()
    for m,folder in folders.items():
     b=read(folder/'points.parquet',['pred','baseline','mask','label'])
     if not b.index.equals(a.index):b=b.reindex(a.index)
     assert np.array_equal(b['mask'],a['mask']) and np.allclose(b.label[a['mask']],a.truth[a['mask']],atol=1e-4)
     if 'residual' not in a:a['residual']=b.baseline
     else:assert np.allclose(b.baseline,a.residual,atol=1e-5)
     a[m]=b.pred
    cols=['nwp','residual',*folders]
    assert np.isfinite(a[cols]).all().all()
    wind=np.sqrt(a.loc[a['mask'],cols].sub(a.truth[a['mask']],axis=0).pow(2).groupby(level=0).mean()).mean().to_dict()
    for m,folder in folders.items():
     reported=json.loads((folder/'summary.json').read_text())['wind']['farms'][f]['overall']['rmse']
     assert abs(wind[m]-reported)<1e-4,(m,wind[m],reported)
    mapping=fit_power_map(d,h);totals=None
    for ti in ts:
     part=a.loc[ti].reset_index()
     part['obs']=powertruth(ti,part.origin,part.lead_idx)
     part=part.set_index(['origin','lead_idx'])
     z=pd.DataFrame({m:apply_map(mapping[ti],part[m]) for m in cols},index=part.index)
     z['obs']=part.obs
     totals=z if totals is None else totals.add(z)
    totals=totals.dropna()
    pw=np.sqrt(totals[cols].sub(totals.obs,axis=0).pow(2).mean()).to_dict()
    k=f'{d}-{h//6}'
    scores[k]=dict(wind=wind,power=pw,wind_points=int(a['mask'].sum()),power_points=len(totals))
    frames[k]=a.loc[t].reset_index()
    curves[k]=mapping[t]
    print(f,k,wind['center'],wind['grid_summary'],len(totals),flush=True)
  days=[]
  for date in pd.date_range('2023-09-04','2023-10-28',tz='UTC'):
   ok=True
   for k,p in frames.items():
    H=int(k.split('-')[1])
    subset=p[p.origin.isin(pd.date_range(date,periods=72//H,freq=f'{H}h'))]
    if len(subset)!=432 or not subset['mask'].all():ok=False;break
   if ok:
    y=subset.truth.to_numpy()
    sm=y.reshape(-1,6).mean(1)
    days.append((np.std(sm)-.55*np.std(np.diff(y)),date))
  date=max(days)[1];configs={}
  for k,p in frames.items():
   H=int(k.split('-')[1]);q=p[p.origin.isin(pd.date_range(date,periods=72//H,freq=f'{H}h'))].sort_values(['origin','lead_idx'])
   c=curves[k];w=sc['wind'];y=sc['power']
   from coldstart.manifest import origin_bounds,SELECT_HOURS
   lo,_,hi=origin_bounds(int(k.split('-')[0]),6*H);hi-=pd.Timedelta(hours=SELECT_HOURS)
   ok=(sc['ns']>=lo.value)&(sc['ns']<hi.value)&np.isfinite(w)&np.isfinite(y)&(w>=0)&(y>=0)
   assert ok.sum()==c['n_pairs']
   i=np.flatnonzero(ok);i=i[np.linspace(0,len(i)-1,600).astype(int)]
   c.update(pairs=np.column_stack([w[i],y[i]]).round(3).tolist(),fit_start=str(lo),fit_end_exclusive=str(hi))
   configs[k]=dict(series={col:q[col].astype(float).round(5).tolist() for col in ['truth',*scores[k]['wind']]},scores=scores[k],curve=c)
  out[f]=dict(turbine=t,date=str(date)[:10],configs=configs)
  print('selected',date,len(days),flush=True);dump('grid_v3',out)
def correlations():
 rows=[]
 for split in ['train','report']:
  z=np.load(ext/'cache/D14/H144'/f'{split}.npz')
  a={k:z[k] for k in ['label','restore','mask','origin_ns','farm','turbine','init_ns','features']}
  assert (a['init_ns']+7*3600*10**9<=a['origin_ns']).all()
  for h in [1,4,24]:
   j=6*h-1
   feats=a['features'][:,j,:]
   x=pd.DataFrame(dict(farm=a['farm'],origin=a['origin_ns'],t=a['turbine'],init=a['init_ns'],future=a['label'][:,j]+a['restore'][:,j],center=feats[:,0],grid=feats[:,4],spread=feats[:,1],span=feats[:,3]-feats[:,2],change=feats[:,11],along=feats[:,6],across=feats[:,7]))
   x=x[a['mask'][:,j]].copy()
   for t,g in x.groupby('t'):
    s=pc.MAKER.scada(t);idx=np.searchsorted(s['ns'],g.origin)
    assert np.all(s['ns'][idx]==g.origin.values)
    x.loc[g.index,'obs']=s['wind'][idx]
   x['delta']=x.future-x.obs
   y=x.drop(columns='t').groupby(['farm','origin']).mean().reset_index()
   y['h']=h;y['split']=split
   rows.append(y)
 pd.concat(rows).to_csv('corr_v3.csv',index=False)
if __name__=='__main__':recover();correlations()

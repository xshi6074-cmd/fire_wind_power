import os,json,time,hashlib,argparse,random,math,fcntl
from pathlib import Path
import numpy as np,pandas as pd,torch
from peft import PeftModel
from fm_finetune import configs as C
from fm_finetune.models import load_base_model,attach_lora
from fm_finetune.data import WindowMaker,STEP_NS
from fm_finetune.evaluate import score
from .math_ops import copy_penalty,JointHead,mixture_nll,event_flags,sample_joint

BASE=Path('/data2/zian/kp_runs/coldstart-24h-20261201')
FM=Path('/data2/zian/kp_runs/fm-finetune-20261126-share3')
REF=FM/'full_eval/points/frozen__W_DIRECT__chronos2.parquet'
def write(p,d):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);t=p.with_suffix('.tmp');t.write_text(json.dumps(d,indent=2,default=str));t.replace(p)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def keys(farm,D,H,split):
 if split=='report':
  d=pd.read_parquet(REF,columns=['farm','turbine','origin']);d=d[d.farm==farm].drop_duplicates();return d.to_dict('records')
 path=BASE/'manifests'/('DFULL_H144' if D=='FULL' else f'D{D}_H{H}')/(split+'_keys.json')
 return [k for k in json.loads(path.read_text()) if k['farm']==farm]

def data(root,farm,D,H,split):
 lockpath=Path(root)/'cache'/f'{farm}_D{D}_H{H}_{split}.lock';lockpath.parent.mkdir(parents=True,exist_ok=True)
 with lockpath.open('a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX)
  return _data(root,farm,D,H,split)

def _data(root,farm,D,H,split):
 p=Path(root)/'cache'/f'{farm}_D{D}_H{H}_{split}.npz'
 if p.exists():return list(np.load(p,allow_pickle=True)['records'])
 m=WindowMaker('W_NWP_ERROR',432,144);out=[]
 for k in keys(farm,D,H,split):
  origin=pd.Timestamp(k['origin']);rec,why=m.make_window(k['farm'],k['turbine'],origin);assert rec is not None,(k,why)
  init=int(pd.Timestamp(rec['nwp_init_future']).value);assert init+int(pd.Timedelta(hours=7).value)<=origin.value
  s0,values=m.speed(farm,init);idx=int((origin.value-init-s0)//STEP_NS);assert 0<=idx<len(values)
  sc=m.scada(k['turbine']);j=int((origin.value-sc['ns'][0])//STEP_NS)
  now=float(sc['wind'][j]) if sc['wind_valid'][j] else float('nan')
  rec['copy']=rec['restore']+now-float(values[idx]);rec['label_mask']=rec['label_mask'] & (np.arange(144)<H)
  rec['key']={**k,'origin':str(origin)};out.append(rec)
 p.parent.mkdir(exist_ok=True,parents=True);tmp=p.with_suffix('.tmp.npz');np.savez(tmp,records=np.array(out,dtype=object));tmp.replace(p)
 return out

def batch(records,ids):
 rr=[records[i] for i in ids]
 return {k:torch.as_tensor(np.stack([r[k] for r in rr]),device='cuda',dtype=torch.bool if k=='label_mask' else torch.float32) for k in ['hist','label','label_mask','restore','copy']}

def model_load(adapter=None,train=True):
 model=load_base_model('chronos2',C.MODELS['chronos2']['snapshot'],device='cuda')
 if adapter:model=PeftModel.from_pretrained(model,adapter,is_trainable=train)
 else:model,_=attach_lora(model,'chronos2','attn_qkvo',C.SHARED['lora'])
 for name,p in model.named_parameters():
  if p.requires_grad:assert 'lora_' in name,name
 if not train:
  for p in model.parameters():p.requires_grad_(False)
 return model

def forward(model,b,H,loss=False,features=False):
 captured=[];handle=None
 if features:
  inner=model.get_base_model();handle=inner.output_patch_embedding.register_forward_pre_hook(lambda module,args:captured.append(args[0]))
 try:
  args=dict(context=b['hist'],context_mask=torch.ones_like(b['hist']),num_output_patches=9)
  if loss:args.update(future_target=torch.nan_to_num(b['label']),future_target_mask=b['label_mask'].float())
  out=model(**args);p=out.quantile_preds[:,out.quantile_preds.shape[1]//2,:H]+b['restore'][:,:H]
  f=None
  if features:
   indices=torch.arange(H-5,H,device=p.device)//16;f=captured[0][:,indices].flatten(1)
  return p,out.loss,f
 finally:
  if handle:handle.remove()

@torch.no_grad()
def infer(model,records,H,features=False):
 model.eval();ps=[];fs=[]
 for start in range(0,len(records),16):
  b=batch(records,range(start,min(start+16,len(records))));p,_,f=forward(model,b,H,features=features);assert torch.isfinite(p).all();ps.append(p.cpu().numpy())
  if features:fs.append(f.cpu().numpy())
 return np.concatenate(ps),np.concatenate(fs) if features else None

def score_export(root,records,pred,H,tag):
 rows=[]
 for r,p in zip(records,pred):
  rows.extend(dict(**r['key'],lead_idx=j,pred=float(p[j]),copy=float(r['copy'][j])) for j in range(H))
 df=pd.DataFrame(rows);df.origin=pd.to_datetime(df.origin,utc=True)
 farms=set(df.farm);ref=pd.read_parquet(REF,columns=['farm','turbine','origin','lead_idx','label','mask']);ref=ref[ref.farm.isin(farms)&(ref.lead_idx<H)];ref.origin=pd.to_datetime(ref.origin,utc=True)
 merged=ref.merge(df,on=['farm','turbine','origin','lead_idx'],how='left',validate='one_to_one');assert len(merged)==len(df) and merged.pred.notna().all()
 merged.to_parquet(root/(tag+'_points.parquet'),index=False);s=score(merged,0,len(records),'W_DIRECT')
 valid=merged['mask'] & np.isfinite(merged['copy']);e=(merged.label-merged['copy']).abs();new=(merged.label-merged.pred).abs()
 s['copy_diagnostics']={name:dict(n=int(m.sum()),copy_mae=float(e[m].mean()),prediction_mae=float(new[m].mean()),mean_error_reduction_ms=float((e[m]-new[m]).mean())) for name,m in [('copy_wrong',valid&(e>1)),('copy_accurate',valid&(e<=1))]}
 write(root/(tag+'_score.json'),s);return s

def train_lora(job,root,out):
 H=job['H'];farm=job['farm'];D=job['D'];train=data(root,farm,D,H,'train');sel=data(root,farm,D,H,'select')
 adapter=job.get('init');model=model_load(adapter);initial={n:p.detach().cpu().clone() for n,p in model.named_parameters() if p.requires_grad}
 optimizer=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=1e-5);best=float('inf');stale=step=0;history=[]
 for epoch in range(1,31):
  model.train();ids=np.random.RandomState(42+epoch).permutation(len(train));loss_sum=0
  for group in range(0,len(ids),32):
   groupids=ids[group:group+32];den=sum(int(train[i]['label_mask'][:H].sum()) for i in groupids)
   if not den:continue
   optimizer.zero_grad(set_to_none=True)
   for start in range(0,len(groupids),8):
    b=batch(train,groupids[start:start+8]);count=int(b['label_mask'][:,:H].sum());p,native,_=forward(model,b,H,loss=True)
    loss=native
    if job['penalty']:loss=loss+.1*copy_penalty(p,b['label'][:,:H]+b['restore'][:,:H],b['copy'][:,:H],b['label_mask'][:,:H])
    assert torch.isfinite(loss);(loss*(count/den)).backward();loss_sum+=float(loss.detach())
   # Fail on actual invalid gradients; FP64 norm avoids overflow of finite squares.
   grads=[p.grad for p in model.parameters() if p.grad is not None];assert all(torch.isfinite(g).all() for g in grads)
   norm=torch.stack([g.double().norm() for g in grads]).norm();coef=(1/(norm+1e-6)).clamp(max=1)
   for g in grads:g.mul_(coef.to(g.dtype))
   optimizer.step();step+=1
   if step%50==0:write(out/'progress.json',dict(epoch=epoch,step=step,phase='train'))
   if step>=30000:break
  p,_=infer(model,sel,H);y=np.stack([r['label'][:H]+r['restore'][:H] for r in sel]);mask=np.stack([r['label_mask'][:H] for r in sel]);metric=float(np.mean((p[mask]-y[mask])**2));history.append(dict(epoch=epoch,step=step,selection_mse=metric));write(out/'history.json',history)
  if metric<best:best=metric;stale=0;model.save_pretrained(out/'adapter')
  elif epoch>=3:stale+=1
  if stale>=5 or step>=30000:break
 assert any(not torch.equal(p.detach().cpu(),initial[n]) for n,p in model.named_parameters() if n in initial),'LoRA did not update'
 del model,optimizer;torch.cuda.empty_cache();model=model_load(out/'adapter',train=False)
 # Independent fresh reload, same input and P50 restoration.
 probe,_=infer(model,sel[:8],H);reload=model_load(out/'adapter',train=False);again,_=infer(reload,sel[:8],H);assert np.max(np.abs(probe-again))<1e-4
 del reload;torch.cuda.empty_cache()
 result=dict(job=job,history=history,optimizer_steps=step,selection_mse=best,adapter_sha256=sha(out/'adapter/adapter_model.safetensors'),reload_max_abs=float(np.max(np.abs(probe-again))),point_output='P50',init_adapter=adapter)
 if D!='FULL':
  report=data(root,farm,D,H,'report');p,_=infer(model,report,H);result['score']=score_export(out,report,p,H,'report')
 write(out/'summary.json',result)

def features(model,records,H):
 p,x=infer(model,records,H,features=True);y=np.stack([r['label'][H-5:H]+r['restore'][H-5:H] for r in records]);mask=np.stack([r['label_mask'][H-5:H] for r in records]).all(1)
 return p,x,y,mask

def joint(job,root,out):
 H=job['H'];model=model_load(job['init'],train=False);datasets=[data(root,job['farm'],job['D'],H,s) for s in ['train','select','report']]
 prepared=[features(model,rr,H) for rr in datasets];del model;torch.cuda.empty_cache()
 p,x,y,mask=prepared[0];sigma=max(.3,float(np.sqrt(np.mean((p[mask,-5:]-y[mask])**2))));mu=x[mask].mean(0);sd=x[mask].std(0).clip(.01)
 head=JointHead(x.shape[1]).cuda();optimizer=torch.optim.AdamW(head.parameters(),lr=1e-3);best=float('inf');stale=step=0;history=[]
 def tensors(item,ids):
  p,x,y,m=item;return [torch.as_tensor(a,device='cuda',dtype=torch.float32) for a in [(x[ids]-mu)/sd,p[ids,-5:],y[ids]]]
 for epoch in range(1,31):
  head.train();ids=np.random.RandomState(42+epoch).permutation(np.flatnonzero(prepared[0][3]));total=0
  for st in range(0,len(ids),256):
   a,b,c=tensors(prepared[0],ids[st:st+256]);means,logits=head(a,b);loss=mixture_nll(c,means,logits,sigma);assert torch.isfinite(loss);optimizer.zero_grad();loss.backward();optimizer.step();step+=1
   if step>=30000:break
  head.eval();ids=np.flatnonzero(prepared[1][3]);vals=[]
  with torch.no_grad():
   for st in range(0,len(ids),256):
    a,b,c=tensors(prepared[1],ids[st:st+256]);means,logits=head(a,b);vals.append((float(mixture_nll(c,means,logits,sigma)),len(a)))
  metric=sum(v*n for v,n in vals)/sum(n for _,n in vals);history.append(dict(epoch=epoch,step=step,nll=metric));write(out/'history.json',history)
  if metric<best:best=metric;stale=0;torch.save(head.state_dict(),out/'head.pt')
  elif epoch>=3:stale+=1
  if stale>=5 or step>=30000:break
 head.load_state_dict(torch.load(out/'head.pt',weights_only=True));head.eval()
 # Event amplitude chosen only from selection labels; fixed algorithm for all cells.
 select_y=prepared[1][2][prepared[1][3]];tau=float(np.clip(np.quantile(np.abs(np.diff(select_y,axis=1)),.9),.5,2.))
 def collect(item):
  ids=np.flatnonzero(item[3]);allmu=[];allz=[]
  with torch.no_grad():
   for st in range(0,len(ids),256):
    a,b,c=tensors(item,ids[st:st+256]);m,z=head(a,b);allmu.append(m.cpu());allz.append(z.cpu())
  return ids,torch.cat(allmu),torch.cat(allz)
 sv,sm,sz=collect(prepared[1]);sp=event_flags(sample_joint(sm,sz,sigma),tau).float().mean(1);sy=event_flags(torch.tensor(prepared[1][2][sv]),tau)
 thresholds=[]
 for j in range(4):
  choices=[]
  for alarm in np.arange(.01,1,.01):
   yes=sp[:,j]>=alarm;tp=int((yes&sy[:,j]).sum());fp=int((yes&~sy[:,j]).sum());fn=int((~yes&sy[:,j]).sum());choices.append((2*tp/max(2*tp+fp+fn,1),alarm))
  thresholds.append(float(max(choices)[1]))
 ids,means,logits=collect(prepared[2]);p,x,y,valid=prepared[2];mix=(means*logits.softmax(-1)[:,:,None]).sum(1).numpy();prob=event_flags(sample_joint(means,logits,sigma),tau).float().mean(1).numpy();truth=event_flags(torch.tensor(y[ids]),tau).numpy();baseline=p[ids,-5:];events={}
 for j,name in enumerate(['peak','valley','rise','fall']):
  yes=prob[:,j]>=thresholds[j];actual=truth[:,j];tp=int((yes&actual).sum());fp=int((yes&~actual).sum());events[name]=dict(events=int(actual.sum()),base_rate=float(actual.mean()),recall=tp/max(int(actual.sum()),1),precision=tp/max(int(yes.sum()),1),false_alarms=fp,brier=float(np.mean((prob[:,j]-actual)**2)),alarm=thresholds[j],center_shift_ms=float((mix[actual,2]-baseline[actual,2]).mean()) if actual.any() else None,pr=[dict(threshold=float(a),recall=float(((prob[:,j]>=a)&actual).sum()/max(actual.sum(),1)),precision=float(((prob[:,j]>=a)&actual).sum()/max((prob[:,j]>=a).sum(),1))) for a in [.01,.05,.1,.2,.5,.8]],calibration=[dict(lo=float(a),n=int(((prob[:,j]>=a)&(prob[:,j]<a+.2)).sum()),predicted=float(prob[(prob[:,j]>=a)&(prob[:,j]<a+.2),j].mean()) if ((prob[:,j]>=a)&(prob[:,j]<a+.2)).any() else None,observed=float(actual[(prob[:,j]>=a)&(prob[:,j]<a+.2)].mean()) if ((prob[:,j]>=a)&(prob[:,j]<a+.2)).any() else None) for a in np.arange(0,1,.2)])
  issued=event_flags(torch.tensor(baseline),tau).numpy()[:,j];hits=int((issued&actual).sum())
  events[name]['J0']=dict(recall=hits/max(int(actual.sum()),1),precision=hits/max(int(issued.sum()),1),false_alarms=int((issued&~actual).sum()),brier=float(np.mean((issued.astype(float)-actual)**2)))
 changed=p.copy();changed[ids,-5:]=mix;fullscore=score_export(out,datasets[2],changed,H,'report')
 quiet=(np.abs(np.diff(y[ids],axis=1)).max(1)<tau/2)
 np.savez(out/'joint_report.npz',indices=ids,means=means.numpy(),probabilities=logits.softmax(-1).numpy(),event_probabilities=prob,truth=y[ids],base=baseline)
 check=JointHead(x.shape[1]);check.load_state_dict(torch.load(out/'head.pt',map_location='cpu',weights_only=True));check.eval();a,b,_=tensors(prepared[1],sv[:8]);m,z=head(a,b);mm,zz=check(a.cpu(),b.cpu());assert np.max(np.abs(m.detach().cpu().numpy()-mm.detach().numpy()))<1e-4
 write(out/'summary.json',dict(job=job,sigma_ms=sigma,sigma_source='train five-point P50 residual RMSE, floor 0.3 m/s',event_tau_ms=tau,event_tau_source='selection 90th absolute 10min increment, clipped [0.5,2]',thresholds=thresholds,events=events,fivepoint_rmse_J0=float(np.sqrt(np.mean((baseline-y[ids])**2))),fivepoint_rmse_J2=float(np.sqrt(np.mean((mix-y[ids])**2))),component_separation_ms=float(torch.pdist(means.reshape(-1,15)[:1]).mean()) if len(means)==0 else float((means[:,0]-means[:,1]).square().mean().sqrt()),quiet_extra_change_ms=float((np.abs(np.diff(mix[quiet],axis=1))-np.abs(np.diff(baseline[quiet],axis=1))).mean()) if quiet.any() else None,history=history,score=fullscore))
 np.savez(out/'normalization.npz',mean=mu,std=sd)
 # Fixed cases are the first two complete report origins, never selected by error.
 import matplotlib
 matplotlib.use('Agg')
 import matplotlib.pyplot as plt
 fig,axes=plt.subplots(1,2,figsize=(12,4))
 for k,ax in enumerate(axes):
  r=datasets[2][ids[k]];lead=np.arange(H-4,H+1)*10
  ax.plot(lead,y[ids[k]],'k-o',label='observed');ax.plot(lead,baseline[k],'-o',label='J0 P50');ax.plot(lead,mix[k],'-o',label='J2 mixture mean')
  for m in range(3):ax.plot(lead,means[k,m],':',alpha=.5)
  ax.set_title(r['key']['turbine']+'\n'+r['key']['origin']);ax.set_xlabel('lead minutes: one origin');ax.set_ylabel('m/s');ax.legend(fontsize=8)
 fig.tight_layout();fig.savefig(out/'fixed_cases.png',dpi=140);plt.close(fig)

def main():
 a=argparse.ArgumentParser();a.add_argument('--job',required=True);a.add_argument('--root',required=True);args=a.parse_args();job=json.loads(Path(args.job).read_text());root=Path(args.root);out=root/'runs'/job['id'];out.mkdir(parents=True,exist_ok=True)
 torch.set_num_threads(2);torch.manual_seed(42);np.random.seed(42)
 if (out/'summary.json').exists():raise FileExistsError(out/'summary.json')
 write(out/'job.json',job)
 if job['kind']=='joint':joint(job,root,out)
 elif job['kind']=='zero':
  model=model_load(job['init'],train=False);rr=data(root,job['farm'],'FULL',job['H'],'report');p,_=infer(model,rr,job['H']);write(out/'summary.json',dict(job=job,score=score_export(out,rr,p,job['H'],'report'),D_aliases=[7,14,30,90],point_output='P50'))
 else:train_lora(job,root,out)
if __name__=='__main__':main()

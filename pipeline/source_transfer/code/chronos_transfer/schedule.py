"""K->P complete graph before P->K, three physical GPUs, no recursive rollout."""
import json,pathlib,subprocess,fcntl,os,time,hashlib
from .run import keys,write,REF,BASE
ROOT=pathlib.Path('/data2/zian/kp_runs/chronos-transfer-joint-20261205')
PY='/data2/zian/miniconda3/envs/flygcl/bin/python'
LEGACY='/data2/zian/workspaces/fire_wind_power-fm/parts/wind_prediction/code'
LOCKROOT=pathlib.Path('/data2/zian/kp_runs/wind-extensions-20261203/gpu_locks')

def plan():
 ROOT.mkdir(exist_ok=True);jobs=[];counts=[]
 for direction,(source,target) in enumerate([('Kelmarsh','Penmanshiel'),('Penmanshiel','Kelmarsh')]):
  for H in [6,24,144]:
   prefix=f'{source}_to_{target}_H{H}';sources={}
   for S in [0,1]:
    sid=prefix+f'_S{S}';sources[S]=sid;jobs.append(dict(id=sid,kind='lora',farm=source,D='FULL',H=H,penalty=bool(S),deps=[],phase=direction))
    jobs.append(dict(id=prefix+f'_Z{S}',kind='zero',farm=target,D='FULL',H=H,penalty=False,init=str(ROOT/'runs'/sid/'adapter'),deps=[sid],phase=direction))
   for D in [7,14,30,90]:
    for name,S,penalty in [('A',0,False),('B',0,True),('C',1,False),('D',1,True),('T',None,False)]:
     jid=prefix+f'_D{D}_{name}';jobs.append(dict(id=jid,kind='lora',farm=target,D=str(D),H=H,penalty=penalty,init=str(ROOT/'runs'/sources[S]/'adapter') if S is not None else None,deps=[sources[S]] if S is not None else [],phase=direction))
    aid=prefix+f'_D{D}_A';jobs.append(dict(id=prefix+f'_D{D}_J2',kind='joint',farm=target,D=str(D),H=H,penalty=False,init=str(ROOT/'runs'/aid/'adapter'),deps=[aid],phase=direction))
  # Validate all registered keysets and label intervals before any dispatch.
  for farm,Ds in [(source,['FULL']),(target,['7','14','30','90'])]:
   for D in Ds:
    for H in [6,24,144]:
     import pandas as pd
     tr=keys(farm,D,H,'train');se=keys(farm,D,H,'select');re=keys(farm,D,H,'report');assert tr and se and re
     last=max(pd.Timestamp(k['origin'])+pd.Timedelta(minutes=10*H) for k in tr);first=min(pd.Timestamp(k['origin']) for k in se)
     assert last<=first and max(pd.Timestamp(k['origin'])+pd.Timedelta(minutes=10*H) for k in se)<=pd.Timestamp('2023-09-01',tz='UTC')
     assert all(k['farm']==farm for k in tr+se+re)
     if D!='FULL':assert min(pd.Timestamp(k['origin'])-pd.Timedelta(minutes=4310) for k in tr+se)>=pd.Timestamp('2023-09-01',tz='UTC')-pd.Timedelta(days=int(D))
     counts.append(dict(farm=farm,D=D,H=H,train=len(tr),select=len(se),report=len(re)))
 assert len(jobs)==168 and len({j['id'] for j in jobs})==168
 jobs.sort(key=lambda j:(j['phase'],0 if j['kind']=='lora' and j['D']=='FULL' else 1 if j['kind']=='joint' else 2 if j['kind']=='lora' else 3))
 for j in jobs:write(ROOT/'configs'/(j['id']+'.json'),j)
 write(ROOT/'plan.json',dict(jobs=jobs,keysets=counts,tau_ms=1,alpha=.5,lambda_extra=.1,penalty_unit_ms=1,gpus=[5,6,7],phase_order=['K->P','P->K'],native_loss=True,point='P50',joint='3-component isotropic five-dimensional Gaussian; shared fixed sigma from training residual RMSE, floor .3 m/s'))
 return jobs

def main():
 ROOT.mkdir(exist_ok=True);guard=(ROOT/'scheduler.lock').open('a');fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
 jobs=plan();state={j['id']:dict(job=j,status='pending') for j in jobs};active={}
 for j in jobs:
  if (ROOT/'runs'/j['id']/'summary.json').exists():state[j['id']]['status']='done'
 while any(v['status'] in ['pending','running'] for v in state.values()):
  for gpu,(proc,lock,jid,log) in list(active.items()):
   rc=proc.poll()
   if rc is not None:
    state[jid].update(status='done' if rc==0 and (ROOT/'runs'/jid/'summary.json').exists() else 'failed',exit=rc);lock.close();log.close();del active[gpu]
  phase=0 if any(v['job']['phase']==0 and v['status'] in ['pending','running'] for v in state.values()) else 1
  cards={int(a[0]):a for a in [[v.strip() for v in l.split(',')] for l in subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,memory.used,utilization.gpu','--format=csv,noheader,nounits'],text=True).splitlines()]}
  busy=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader'],text=True)
  for gpu in [5,6,7]:
   if gpu in active or cards[gpu][1] in busy or int(cards[gpu][2])>=500:continue
   lock=(LOCKROOT/f'gpu{gpu}.lock').open('a')
   try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
   except BlockingIOError:lock.close();continue
   chosen=None
   for j in jobs:
    st=state[j['id']]
    if st['status']!='pending' or j['phase']!=phase:continue
    if any(state[d]['status'] in ['failed','blocked'] for d in j['deps']):st['status']='blocked';continue
    if all(state[d]['status']=='done' for d in j['deps']):chosen=j;break
   if chosen is None:lock.close();continue
   jid=chosen['id'];logpath=ROOT/'logs'/(jid+'.log');logpath.parent.mkdir(exist_ok=True);log=logpath.open('a')
   env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu),PYTHONPATH=str(ROOT/'code')+':'+LEGACY,KP_DATA_ROOT='/data2/zian/kp_data',KP_RUN_DIR='/data2/zian/kp_runs/fm-finetune-20261126-share3',OMP_NUM_THREADS='2')
   proc=subprocess.Popen([PY,'-m','chronos_transfer.run','--job',str(ROOT/'configs'/(jid+'.json')),'--root',str(ROOT)],env=env,stdout=log,stderr=subprocess.STDOUT)
   state[jid].update(status='running',pid=proc.pid,gpu=gpu);active[gpu]=(proc,lock,jid,log)
  write(ROOT/'status.json',dict(tasks=state,counts={s:sum(x['status']==s for x in state.values()) for s in ['done','running','pending','failed','blocked']},active_phase=phase,max_cards=3))
  time.sleep(30)
if __name__=='__main__':main()

"""Three workers; dependency-aware queue with compact status and per-job logs."""
from pathlib import Path
import os
import json
import subprocess
import sys
import time

ROOT=Path(__file__).resolve().parent
GPUS=[1,4,6]


if __name__=='__main__':
    jobs=json.loads((ROOT/'plan.json').read_text());pending=list(jobs);active={};done=set();failed={}
    blocked=json.loads((ROOT/'blocked.json').read_text()) if (ROOT/'blocked.json').exists() else {}
    # Existing results remain reusable, partial jobs require deliberate repair.
    for job in jobs:
        target=ROOT/'runs'/job['id']/('pipeline.json' if job['kind']=='source' else 'summary.json')
        if target.exists():done.add(job['id'])
    pending=[j for j in pending if j['id'] not in done and j['id'] not in blocked]
    while pending or active:
        for gpu,(process,job,log) in list(active.items()):
            code=process.poll()
            if code is None:continue
            log.close()
            artifact=ROOT/'runs'/job['id']/('pipeline.json' if job['kind']=='source' else 'summary.json')
            if code==0 and artifact.exists():done.add(job['id'])
            else:failed[job['id']]=code
            del active[gpu]
        for gpu in GPUS:
            if gpu in active:continue
            runnable=next((j for j in pending if set(j['deps'])<=done),None)
            if not runnable:continue
            pending.remove(runnable)
            file=ROOT/'jobs'/f"{runnable['id']}.json";file.parent.mkdir(exist_ok=True)
            file.write_text(json.dumps(runnable,indent=2))
            log=(ROOT/'logs'/f"{runnable['id']}.log").open('a')
            env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu),OMP_NUM_THREADS='4',MKL_NUM_THREADS='4')
            proc=subprocess.Popen([sys.executable,str(ROOT/'run.py'),'--job',str(file)],env=env,stdout=log,stderr=log)
            active[gpu]=(proc,runnable,log)
        status=dict(total=len(jobs),done=len(done),failed=failed,blocked=blocked,pending=len(pending),
                    active=[dict(id=j['id'],gpu=g,pid=p.pid) for g,(p,j,_) in active.items()])
        temp=ROOT/'status.tmp';temp.write_text(json.dumps(status,indent=2));temp.replace(ROOT/'status.json')
        if not active and pending and all(any(d in failed for d in j['deps']) for j in pending):break
        time.sleep(20)

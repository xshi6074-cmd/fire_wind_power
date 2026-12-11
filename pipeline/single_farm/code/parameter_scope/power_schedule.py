"""Prepare on CPU, then use each of the four adaptation workers' released GPUs."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent
SCOPE = Path('/data2/zian/kp_runs/parameter-scope-20261210')
ENV = dict(os.environ, KP_LEGACY_CODE='/data2/zian/workspaces/fire_wind_power-fm/parts/wind_prediction/code',
           KP_COLD_RUN_ROOT=str(ROOT), CUDA_VISIBLE_DEVICES='')
JOBS = [{'D':d,'H':h} for h in [6,24,144] for d in [14,30,90]]


def status(state):
    temp=ROOT/'status.tmp'
    temp.write_text(json.dumps(state,indent=2))
    temp.replace(ROOT/'status.json')


if __name__ == '__main__':
    state={'phase':'cpu_curve_fit_and_preflight','done':0,'total':9,'active':[]}
    status(state)
    with (ROOT/'prepare.log').open('a') as log:
        code=subprocess.call([sys.executable,str(ROOT/'power_run.py'),'prepare'],env=ENV,stdout=log,stderr=log)
    if code:
        status(dict(state,phase='prepare_failed',exit_code=code))
        sys.exit(code)
    state['phase']='awaiting_acceptance'
    status(state)
    while not (ROOT/'ACCEPTED').exists():
        time.sleep(10)
    active={}
    failed=[]
    while JOBS or active:
        for gpu,(process,job,log) in list(active.items()):
            code=process.poll()
            if code is not None:
                log.close()
                if code:failed.append(dict(job,gpu=gpu,exit_code=code))
                else:state['done']+=1
                del active[gpu]
        # The current GPU0 cell finishes; that worker subsequently moves to GPU4.
        for arm,gpu in [('joint_lora',4),('qkvo_full',1),('output_full',2),('joint_full',3)]:
            path=SCOPE/('status_'+arm+'.json')
            if not JOBS or gpu in active or not path.exists():continue
            if json.loads(path.read_text())['phase']!='complete':continue
            job=JOBS.pop(0)
            log=(ROOT/f"D{job['D']}_H{job['H']}.log").open('a')
            env=dict(ENV,CUDA_VISIBLE_DEVICES=str(gpu))
            process=subprocess.Popen([sys.executable,str(ROOT/'power_run.py'),'cell','--D',str(job['D']),
                                      '--H',str(job['H'])],env=env,stdout=log,stderr=log)
            active[gpu]=(process,job,log)
        state.update(phase='queued_or_running',pending=len(JOBS),failed=failed,
                     active=[dict(job,gpu=gpu,pid=process.pid) for gpu,(process,job,_) in active.items()])
        status(state)
        time.sleep(20)
    status(dict(state,phase='complete_with_failures' if failed else 'complete'))

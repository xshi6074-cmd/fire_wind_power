"""Four fixed GPU workers, gated by real-data adaptation acceptance."""
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import sys
import time

ROOT = Path(__file__).resolve().parent
ARMS = ['joint_lora', 'qkvo_full', 'output_full', 'joint_full']


def write_status(arm, value):
    path = ROOT / ('status_' + arm + '.json')
    temporary = path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value, indent=2))
    temporary.replace(path)


def worker(gpu, arm):
    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), KP_COLD_RUN_ROOT=str(ROOT / arm))
    run = ROOT / 'run.py'
    status = {'arm': arm, 'gpu': gpu, 'phase': 'preflight', 'done': 0, 'total': 9}
    write_status(arm, status)
    with (ROOT / (arm + '.log')).open('a') as log:
        cmd = [sys.executable, str(run), '--arm', arm]
        result = subprocess.run(cmd + ['--preflight'], env=env, stdout=log, stderr=log)
        if result.returncode:
            write_status(arm, dict(status, phase='preflight_failed', exit_code=result.returncode))
            return
        status['phase'] = 'awaiting_acceptance'
        write_status(arm, status)
        while not (ROOT / 'ACCEPTED').exists():
            time.sleep(10)
        for horizon in [6, 24, 144]:
            for days in [14, 30, 90]:
                status.update(phase='training_and_evaluation', D=days, H=horizon)
                process = subprocess.Popen(cmd + ['--D', str(days), '--H', str(horizon)],
                                           env=env, stdout=log, stderr=log)
                status['pid'] = process.pid
                write_status(arm, status)
                code = process.wait()
                if code:
                    write_status(arm, dict(status, phase='failed', exit_code=code))
                    return
                status['done'] += 1
                write_status(arm, status)
        write_status(arm, dict(status, phase='complete'))


if __name__ == '__main__':
    os.environ['KP_LEGACY_CODE'] = '/data2/zian/workspaces/fire_wind_power-fm/parts/wind_prediction/code'
    with ThreadPoolExecutor(max_workers=4) as pool:
        list(pool.map(lambda pair: worker(*pair), enumerate(ARMS)))

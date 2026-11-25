"""Sequential GPU inference, preserving all old U results and completed M groups."""
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
for model in ['TimesFM-3.0', 'Chronos-2', 'Timestral-209M', 'Timestral-123M', 'Timestral-28M', 'Timestral-5M']:
    print(f'Starting native M tier: {model}', flush=True)
    batch = '8' if model in ['Timestral-209M', 'Timestral-123M'] else '32'
    subprocess.run([sys.executable, '-u', str(HERE / 'run_multivariate.py'), '--model', model,
                    '--batch-size', batch], check=True)
subprocess.run([sys.executable, '-u', str(HERE / 'score_multivariate.py')], check=True)

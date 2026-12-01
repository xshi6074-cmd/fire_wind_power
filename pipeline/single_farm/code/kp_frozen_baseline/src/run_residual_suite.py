"""Run the signed-residual cohort, then score power after reference add-back."""
import subprocess
import sys
from pathlib import Path
HERE=Path(__file__).resolve().parent
for model in ['Timestral-5M','Timestral-28M','Chronos-2','TimesFM-3.0','Timestral-123M','Timestral-209M']:
    batch='16' if model=='Chronos-2' else '32'
    subprocess.run([sys.executable,'-u',str(HERE/'run_residual_input.py'),'--model',model,'--batch-size',batch],check=True)
subprocess.run([sys.executable,'-u',str(HERE/'score_residual_input.py')],check=True)

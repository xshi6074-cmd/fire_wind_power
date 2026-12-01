"""Use the isolated CUDA torch overlay without modifying the CPU environment."""
import sys
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'.gpu_deps'))

if __name__=='__main__':
    from run_farm_benchmark import main
    main()

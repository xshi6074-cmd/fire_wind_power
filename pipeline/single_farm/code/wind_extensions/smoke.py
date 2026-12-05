"""Small CPU training/reload/export checks. Synthetic data, never a result."""
from pathlib import Path
import argparse
import json
import numpy as np
from .data import save,STEP
from .run import train


def main():
    ap=argparse.ArgumentParser(description=__doc__);ap.add_argument('--out',required=True)
    a=ap.parse_args();out=Path(a.out);out.mkdir(parents=True,exist_ok=False)
    rng=np.random.default_rng(10);summaries=[]
    for h in [6,24,144]:
        files={}
        for split,start in [('train',1000),('select',10000),('report',20000)]:
            rows=[]
            for i in range(4):
                base=np.full(h,5.,dtype=np.float32);hist=rng.normal(size=24).astype(np.float32)
                rows.append(dict(hist=hist,label=np.full(h,1.,dtype=np.float32),restore=base,
                    mask=np.ones(h,dtype=bool),base=base,features=rng.normal(size=(h,12)).astype(np.float32),
                    grid=rng.normal(size=(h,6,9,9)).astype(np.float32),origin_ns=np.int64((start+i)*STEP),
                    init_ns=np.int64((start+i-100)*STEP),base_fit_end_ns=np.int64(0),farm='synthetic',turbine=f't{i}'))
            path=out/f'H{h}_{split}.npz';save(path,rows);files[split]=str(path)
        for mode in ['direct','recursive']:
            dst=out/f'H{h}_{mode}';dst.mkdir()
            cfg=dict(files,arm=mode,info='both',shape=True,raw_grid=True,width=8,seed=42,
                     batch=4,lr=.01,epochs=2,min_epochs=1,patience=1,step_cap=4,device='cpu')
            train(cfg,dst)
            s=json.loads((dst/'summary.json').read_text())
            if not s['wind']['farms']['synthetic']['overall']['rmse']<1.:
                raise AssertionError('simple known correction did not improve')
            summaries.append({'horizon':h,'mode':mode,'reload_max_abs':s['reload_max_abs'],
                              'rmse':s['wind']['farms']['synthetic']['overall']['rmse']})
    (out/'checks.json').write_text(json.dumps(summaries,indent=2),encoding='utf-8')
    print(json.dumps(summaries))


if __name__=='__main__':
    main()

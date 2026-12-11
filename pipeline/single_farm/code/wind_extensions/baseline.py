"""Export baseline forecasts from existing time-ordered checkpoint folds.

Fold JSON list: {keys, snapshot, adapter, fit_end}. fit_end includes selection
labels. Training checkpoints are supplied, not refit implicitly by this CLI.
"""
from pathlib import Path
import argparse
import json
import numpy as np
import pandas as pd
import torch


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--folds',required=True);ap.add_argument('--horizon',type=int,choices=[6,24,144],required=True)
    ap.add_argument('--out',required=True);ap.add_argument('--device',default='cpu');ap.add_argument('--batch',type=int,default=8)
    a=ap.parse_args();out=Path(a.out)
    from fm_finetune.data import WindowMaker
    from fm_finetune.models import load_base_model,predict_windows
    from peft import PeftModel
    if out.exists():
        raise FileExistsError(out)
    rows=[];maker=WindowMaker('W_NWP_ERROR',432,144)
    for fold in json.loads(Path(a.folds).read_text(encoding='utf-8')):
        keys=json.loads(Path(fold['keys']).read_text(encoding='utf-8'))
        end=pd.to_datetime(fold['fit_end'],utc=True)
        begin=pd.to_datetime(fold['fit_start'],utc=True)
        if begin>end:
            raise ValueError('baseline fit_start is after fit_end')
        if any(pd.to_datetime(k['origin'],utc=True)<end for k in keys):
            raise ValueError('fold baseline uses labels unavailable at prediction origin')
        model=load_base_model('chronos2',fold['snapshot'],device=a.device)
        if fold.get('adapter'):
            model=PeftModel.from_pretrained(model,fold['adapter']).to(a.device)
        model.eval()
        for start in range(0,len(keys),a.batch):
            records=[]
            for key in keys[start:start+a.batch]:
                rec,reason=maker.make_window(key['farm'],key['turbine'],pd.to_datetime(key['origin'],utc=True))
                if rec is None:
                    raise ValueError(f'{key}: {reason}')
                records.append(rec)
            batch={'hist':np.stack([r['hist'] for r in records])}
            with torch.no_grad():
                preds=predict_windows(model,'chronos2',[batch],horizon=a.horizon).numpy()
            for rec,pred in zip(records,preds):
                for j in range(a.horizon):
                    rows.append(dict(farm=rec['farm'],turbine=rec['turbine'],origin=rec['origin'],lead_idx=j,
                                     pred=float(pred[j]+rec['restore'][j]),fit_start=begin,fit_end=end))
        del model
    df=pd.DataFrame(rows)
    if df.duplicated(['farm','turbine','origin','lead_idx']).any() or not np.isfinite(df.pred).all():
        raise ValueError('duplicate/nonfinite baseline forecast')
    out.parent.mkdir(parents=True,exist_ok=True);df.to_parquet(out,index=False)
    from .data import digest
    out.with_suffix('.sources.json').write_text(json.dumps({'folds':json.loads(Path(a.folds).read_text(encoding='utf-8')),
                'folds_sha256':digest(a.folds),'output_sha256':digest(out)},indent=2),encoding='utf-8')


if __name__=='__main__':
    main()

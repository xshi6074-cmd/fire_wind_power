"""Materialize the three independent experiment families; never dispatch."""
from pathlib import Path
import argparse
import json


def configs(cache, snapshot=None,days=90):
    for h in [6,24,144]:
        common={'train':str(Path(cache)/f'H{h}/train.npz'),'select':str(Path(cache)/f'H{h}/select.npz'),
                'report':str(Path(cache)/f'H{h}/report.npz'),'seed':42,'batch':32,'lr':1e-5,
                'epochs':30,'min_epochs':3,'patience':5,'step_cap':30000,'device':'cpu',
                'width':32,'arm':'direct','info':'center','shape':False,'raw_grid':True,'penalty':0.,
                'D_days':days,'learning_end':'2023-09-01T00:00:00Z'}
        for info in ['center','members','grid','both']:
            yield f'N1_H{h}_{info}',dict(common,info=info)
        yield f'N1_H{h}_center_field',dict(common,info='grid',grid_center_only=True)
        # Fixed full information: raw fields versus explicit derived encoding.
        yield f'N1_H{h}_both_encoded',dict(common,info='both',shape=True)
        yield f'N1_H{h}_grid_summary',dict(common,info='grid',raw_grid=False)
        if h in [24,144]:
            # C0 is exactly the N1 center head; do not duplicate its training.
            yield f'N2_H{h}_recursive_correction',dict(common,arm='recursive',raw_grid=False)
            yield f'N2_H{h}_direct_recursive',dict(common,arm='direct_recursive',raw_grid=False,
                        snapshot=snapshot,detach_every=6,batch=4,effective_batch=32,eval_batch=32)
        # S1 reuses N1 center head. S2 varies shape, not the weather source.
        yield f'N3_H{h}_shape',dict(common,shape=True,raw_grid=False)


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--cache',required=True);ap.add_argument('--out',required=True);ap.add_argument('--snapshot')
    ap.add_argument('--days',nargs='+',type=int,choices=[7,14,30,90],default=[7,14,30,90])
    a=ap.parse_args();out=Path(a.out);out.mkdir(parents=True,exist_ok=False)
    cells=[]
    for day in a.days:
        for name,cfg in configs(Path(a.cache)/f'D{day}',a.snapshot,day):
            name=f'D{day}_{name}'
            (out/f'{name}.json').write_text(json.dumps(cfg,indent=2),encoding='utf-8');cells.append(name)
    (out/'index.json').write_text(json.dumps({'cells':cells,'aliases':{
        'C0/S1':'same D/H N1 center head; do not retrain'},
        'baseline':'each cache base array = R0/S0, exported and scored in every cell',
        'status':'local plan only; not dispatched'},indent=2),encoding='utf-8')


if __name__=='__main__':
    main()

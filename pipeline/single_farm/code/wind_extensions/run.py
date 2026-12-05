"""Local runner: train/select, reload, export all report points and score."""
from pathlib import Path
import argparse
import json
import random
import numpy as np
import torch
from .core import Correction, ChronosStep, rollout, masked_mse, stable_clip_grad_norm_
from .data import load, split_check, digest
from .diagnostics import five_point


def fit_stats(d):
    f=d['features']; finite=np.isfinite(f)
    count=finite.sum(axis=(0,1)).clip(1)
    mean=np.where(finite,f,0).sum(axis=(0,1))/count
    std=np.sqrt(np.where(finite,(f-mean)**2,0).sum(axis=(0,1))/count).clip(.01)
    stats={'fmean':mean.tolist(),'fstd':std.tolist()}
    if 'grid' in d:
        g=d['grid']
        if not np.isfinite(g).all():
            raise ValueError('raw grid must be finite; no report-specific filtering')
        stats.update(gmean=g.mean(axis=(0,1,3,4)).tolist(),
                     gstd=g.std(axis=(0,1,3,4)).clip(.01).tolist())
    return stats


def tensor_batch(d,ids,stats,device):
    out={k:torch.as_tensor(d[k][ids],device=device,dtype=torch.bool if k=='mask' else torch.float32)
         for k in ['hist','label','restore','mask','base']}
    f=(d['features'][ids]-stats['fmean'])/stats['fstd']
    out['features']=torch.as_tensor(f,dtype=torch.float32,device=device)
    if 'grid' in d:
        g=(d['grid'][ids]-np.asarray(stats['gmean'])[None,None,:,None,None])/np.asarray(stats['gstd'])[None,None,:,None,None]
        out['grid']=torch.as_tensor(g,dtype=torch.float32,device=device)
    return out


def build(cfg):
    if cfg['arm']=='direct_recursive':
        return ChronosStep(cfg['snapshot'],cfg.get('adapter'))
    if cfg['arm'] not in ('direct','recursive'):
        raise ValueError('arm must be direct, recursive or direct_recursive')
    return Correction(cfg['arm'],cfg.get('info','center'),cfg.get('shape',False),
                      cfg.get('width',32),cfg.get('raw_grid',False),cfg.get('grid_center_only',False))


def checkpoint_state(model,cfg):
    state=model.state_dict()
    if cfg['arm']=='direct_recursive':
        names={n for n,p in model.named_parameters() if p.requires_grad}
        state={k:v for k,v in state.items() if k in names}
    return {k:v.detach().cpu().clone() for k,v in state.items()}


def restore_state(model,state,cfg):
    if cfg['arm']!='direct_recursive':
        model.load_state_dict(state)
    else:
        expected={n for n,p in model.named_parameters() if p.requires_grad}
        if set(state)!=expected:
            raise ValueError('LoRA checkpoint trainable parameter keys differ')
        model.load_state_dict(state,strict=False)


def predict(model,b,cfg,training=False):
    detach=cfg.get('detach_every',0) if training else 0
    if cfg['arm']=='direct_recursive':
        # Full freedom: label is used exclusively by loss, never for feedback.
        return rollout(model,b['hist'],b['label'].shape[1],detach)+b['restore']
    return model(b['hist'],b['base'],b['features'],detach_every=detach,grid=b.get('grid'))


@torch.no_grad()
def infer(model,d,stats,cfg,device):
    model.eval();out=[]
    batch=cfg.get('eval_batch',cfg.get('batch',32))
    for start in range(0,len(d['hist']),batch):
        b=tensor_batch(d,slice(start,start+batch),stats,device)
        out.append(predict(model,b,cfg).cpu().numpy())
    p=np.concatenate(out)
    if not np.isfinite(p).all():
        raise ValueError('nonfinite forecast; refusing to remove points')
    return p


def recursive_backward(model,b,cfg,weight=1.):
    """Truncated BPTT: free each chunk graph, supervise every valid point.

    Chunk boundaries detach predicted residuals, never insert true labels.
    Global mask denominator keeps sparse chunks from receiving extra weight.
    """
    hist=b['hist'];h=b['label'].shape[1];chunk=cfg.get('detach_every',6) or h
    total=b['mask'].sum()
    if not total:
        raise ValueError('empty scoring mask')
    loss_value=0.
    for start in range(0,h,chunk):
        stop=min(start+chunk,h)
        r=rollout(model,hist,stop-start)
        mask=b['mask'][:,start:stop]
        p=r+b['restore'][:,start:stop]
        target=b['label'][:,start:stop]+b['restore'][:,start:stop]
        if not torch.isfinite(p).all():
            raise ValueError('nonfinite recursive prediction')
        if mask.any():
            loss=(p[mask]-target[mask]).square().sum()/total
            if cfg.get('penalty',0):
                raise ValueError('correction penalty is not defined for direct recursion')
            (loss*weight).backward();loss_value+=float(loss.detach())
        hist=torch.cat([hist,r.detach()],dim=1)[:,-b['hist'].shape[1]:].detach()
    return loss_value


def check_bundle(cfg,data):
    split_check(**data)
    if cfg.get('learning_end'):
        import pandas as pd
        from .data import STEP
        end=pd.Timestamp(cfg['learning_end']).value
        start=end-int(cfg['D_days'])*86400_000_000_000
        for s in ['train','select']:
            d=data[s]
            if (d['origin_ns'].min()-(d['hist'].shape[1]-1)*STEP<start or
                d['origin_ns'].max()+d['label'].shape[1]*STEP>end):
                raise ValueError('learning windows extend outside D budget')
        for d in data.values():
            if 'base_fit_start_ns' not in d or (d['base_fit_start_ns']<start).any() or (d['base_fit_end_ns']>end).any():
                raise ValueError('baseline training/selection labels extend outside D budget')
        if data['report']['origin_ns'].min()<end:
            raise ValueError('report starts inside learning interval')
    shapes={(d['hist'].shape[1],d['label'].shape[1]) for d in data.values()}
    if len(shapes)!=1:
        raise ValueError('split horizons/history differ')
    if cfg.get('raw_grid',False) and not all('grid' in d for d in data.values()):
        raise ValueError('raw-grid experiment needs grid in all caches')


def train(cfg,out):
    for k,default in [('batch',32),('epochs',30),('step_cap',30000),('patience',5),('min_epochs',3)]:
        if not isinstance(cfg.get(k,default),int) or cfg.get(k,default)<1:
            raise ValueError(f'positive integer required: {k}')
    if cfg.get('penalty',0)<0 or cfg.get('lr',1e-5)<=0:
        raise ValueError('invalid penalty or learning rate')
    if cfg.get('arm')=='direct_recursive' and not cfg.get('snapshot'):
        raise ValueError('direct recursive arm requires local Chronos-2 snapshot')
    device=cfg.get('device','cpu');seed=cfg.get('seed',42)
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    data={s:load(cfg[s]) for s in ['train','select','report']}
    check_bundle(cfg,data)
    stats=fit_stats(data['train']);model=build(cfg).to(device)
    opt=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=cfg.get('lr',1e-5))
    rng=np.random.default_rng(seed);step=0;stale=0;best=float('inf');best_state=None;log=[]
    stop='epoch_cap'
    for epoch in range(1,cfg.get('epochs',30)+1):
        model.train();ids=rng.permutation(len(data['train']['hist']))
        micro_batch=cfg.get('batch',32)
        effective=cfg.get('effective_batch',micro_batch)
        if effective<micro_batch or effective%micro_batch:
            raise ValueError('effective_batch must be a multiple of batch')
        group=0
        for start in range(0,len(ids),micro_batch):
            # Average windows, including partial accumulation at epoch end.
            if group==0:
                opt.zero_grad(set_to_none=True)
                group_size=min(effective,len(ids)-start)
                group_valid=data['train']['mask'][ids[start:start+group_size]].sum()
            if not group_valid:
                continue
            b=tensor_batch(data['train'],ids[start:start+cfg.get('batch',32)],stats,device)
            weight=float(b['mask'].sum())/group_valid
            if not b['mask'].any():
                group+=len(b['hist'])
                if group<group_size:
                    continue
            elif cfg['arm']=='direct_recursive':
                recursive_backward(model,b,cfg,weight)
            else:
                pred=predict(model,b,cfg,training=True)
                loss=masked_mse(pred,b['label']+b['restore'],b['mask'])
                if cfg.get('penalty',0):
                    loss=loss+cfg['penalty']*(pred-b['base']).square().mean()
                (loss*weight).backward()
            if b['mask'].any():group+=len(b['hist'])
            if group<group_size:
                continue
            grad_norm=stable_clip_grad_norm_(model.parameters(),1.)
            if grad_norm>1e8:
                with (out/'gradient_events.jsonl').open('a',encoding='utf-8') as event:
                    event.write(json.dumps({'epoch':epoch,'optimizer_step':step+1,
                        'finite_grad_norm_before_clip':float(grad_norm),
                        'max_norm':1.,'clipping':'l2_max1_fp64_norm_v1'})+'\n')
            opt.step();step+=1
            group=0
            if step==1 or step%50==0:
                (out/'progress.json').write_text(json.dumps({'epoch':epoch,'optimizer_steps':step,'phase':'train'}),encoding='utf-8')
            if step>=cfg.get('step_cap',30000):
                break
        d=data['select'];p=infer(model,d,stats,cfg,device)
        e=(p-(d['label']+d['restore']))[d['mask']]
        metric=float(np.mean(e**2))
        if metric<best:
            best=metric;best_state=checkpoint_state(model,cfg);stale=0
        elif epoch>=cfg.get('min_epochs',3):
            stale+=1
        log.append({'epoch':epoch,'optimizer_steps':step,'select_mse':metric})
        (out/'progress.json').write_text(json.dumps(log[-1]),encoding='utf-8')
        if step>=cfg.get('step_cap',30000):
            stop='step_cap';break
        if stale>=cfg.get('patience',5):
            stop='patience';break
    if best_state is None:
        raise ValueError('no finite selection checkpoint')
    restore_state(model,best_state,cfg)
    payload={'config':cfg,'stats':stats,'state':best_state}
    torch.save(payload,out/'checkpoint.pt')
    # Actual fresh module reload (real FM requires its local pristine snapshot).
    reloaded=build(cfg).to(device)
    restore_state(reloaded,torch.load(out/'checkpoint.pt',map_location=device,weights_only=True)['state'],cfg)
    replay_data={k:v[:2] for k,v in data['select'].items()}
    before=infer(model,replay_data,stats,cfg,device)
    after=infer(reloaded,replay_data,stats,cfg,device)
    if not np.allclose(before,after,atol=1e-5,rtol=1e-5):
        raise ValueError('reload prediction mismatch')
    report=score_export(reloaded,data['report'],stats,cfg,device,out)
    report.update(training=log,stop_reason=stop,reload_max_abs=float(np.max(np.abs(before-after))),
                  cache_sha256={s:digest(cfg[s]) for s in data},config=cfg,
                  checkpoint_sha256=digest(out/'checkpoint.pt'),gradient_clipping='l2_max1_fp64_norm_v1')
    (out/'summary.json').write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf-8')


def score_export(model,d,stats,cfg,device,out):
    import pandas as pd
    from fm_finetune.evaluate import score
    p=infer(model,d,stats,cfg,device);y=d['label']+d['restore'];h=y.shape[1]
    frame=pd.DataFrame({'farm':np.repeat(d['farm'],h),'turbine':np.repeat(d['turbine'],h),
            'origin':pd.to_datetime(np.repeat(d['origin_ns'],h),utc=True),
            'lead_idx':np.tile(np.arange(h),len(y)),'pred':p.ravel(),'label':y.ravel(),
            'mask':d['mask'].ravel(),'baseline':d['base'].ravel()})
    frame.to_parquet(out/'points.parquet',index=False)
    baseframe=frame.copy();baseframe['pred']=baseframe['baseline']
    return {'wind':score(frame,0,len(y),'W_DIRECT'),
            'baseline':score(baseframe,0,len(y),'W_DIRECT'),
            'five_point':five_point(y,d['base'],p,d['mask'],cfg.get('event_threshold',1.)),
            'diagnostic_note':'overlapping windows; quiet is descriptive, not matched controls; no significance claim'}


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--config',required=True);ap.add_argument('--out',required=True)
    ap.add_argument('--checkpoint',help='evaluation only; uses checkpoint config/stats')
    a=ap.parse_args();cfg=json.loads(Path(a.config).read_text(encoding='utf-8'))
    out=Path(a.out);out.mkdir(parents=True,exist_ok=False)
    if a.checkpoint:
        payload=torch.load(a.checkpoint,map_location='cpu',weights_only=True)
        original=payload['config']
        for k in ['arm','info','shape','raw_grid','grid_center_only','width','snapshot','adapter']:
            if cfg.get(k)!=original.get(k):
                raise ValueError(f'checkpoint config mismatch: {k}')
        model=build(cfg).to(cfg.get('device','cpu'));restore_state(model,payload['state'],cfg)
        result=score_export(model,load(cfg['report']),payload['stats'],cfg,cfg.get('device','cpu'),out)
        (out/'summary.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    else:
        train(cfg,out)


if __name__=='__main__':
    main()

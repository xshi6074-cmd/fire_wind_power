"""Curve-only replay and a paired, fixed-curve power-backprop experiment."""
import argparse
import json
import os
from pathlib import Path
import sys

sys.path.insert(0, os.environ['KP_LEGACY_CODE'])
import numpy as np
import pandas as pd
import torch
from peft import PeftModel

from coldstart import train_lora, eval_short, power_route
from coldstart.manifest import load_keys
from coldstart.power_diff import power_labels
from fm_finetune import configs as C, models
from fm_finetune.data import WindowMaker, STATIC, STEP_NS
from fm_finetune.train import make_batches as original_batches, set_seed
from power_curve import fit, predict, RATED

ROOT = Path(__file__).resolve().parent
OLD = Path('/data2/zian/kp_runs')
KEYS = ['farm','turbine','origin','lead_idx']
REFERENCE = ROOT / 'manufacturer_curves.json'


def old_root(horizon):
    return OLD / ('coldstart-24h-20261201' if horizon == 144 else 'coldstart-grid-20261129')


def old_name(days, horizon):
    return f'W_NWP_ERROR__chronos2__attn_qkvo__D{days}_H{horizon}__ep30p5min3cap30000'


def augment(windows, maker, horizon):
    for w in windows:
        w['power'], w['power_mask'] = power_labels(maker, w['turbine'], w['origin'], horizon, 144)
    return windows


def batches(windows, size):
    for start in range(0, len(windows), size):
        chunk = windows[start:start+size]
        b = next(original_batches(chunk, size))
        b.update(restore=np.stack([w['restore'] for w in chunk]),
                 power=np.stack([w['power'] for w in chunk]),
                 power_mask=np.stack([w['power_mask'] for w in chunk]),
                 turbines=[w['turbine'] for w in chunk])
        yield b


def forward_loss(model, batch, curves, power_only=False):
    device = next(model.parameters()).device
    context = torch.as_tensor(batch['hist'], dtype=torch.float32, device=device)
    target = torch.as_tensor(batch['label'], dtype=torch.float32, device=device)
    mask = torch.as_tensor(batch['label_mask'], dtype=torch.float32, device=device)
    output = model(context, context_mask=torch.ones_like(context), num_output_patches=9,
                   future_target=target, future_target_mask=mask)
    quantiles = output.quantile_preds
    wind = quantiles[:, quantiles.shape[1]//2] + torch.as_tensor(batch['restore'], device=device)
    power = torch.stack([predict(curves[t], wind[i]) for i,t in enumerate(batch['turbines'])])
    obs = torch.as_tensor(batch['power'], dtype=torch.float32, device=device)
    valid = torch.as_tensor(batch['power_mask'], dtype=torch.bool, device=device)
    error = (power - torch.nan_to_num(obs)) / RATED
    ploss = torch.where(valid, error.square(), torch.zeros_like(error)).sum()/valid.sum().clamp(min=1)
    return ploss if power_only else output.loss + ploss


def score_predictions(days, horizon, points_path, method, mapping):
    """Reuse authoritative farm scoring on complete-farm, identical report keys."""
    points = pd.read_parquet(points_path, columns=KEYS+['pred'])
    points['origin'] = pd.to_datetime(points.origin, utc=True)
    if not np.isfinite(points.pred).all():
        raise RuntimeError('Non-finite wind predictions')
    maker = WindowMaker('W_DIRECT',432,144)
    curves = mapping['curves']
    points['power_pred'] = np.nan
    points['power_obs'] = np.nan
    for turbine, ix in points.groupby('turbine').groups.items():
        sc = maker.scada(turbine)
        times = points.loc[ix,'origin'].astype('int64').values + (points.loc[ix,'lead_idx'].values+1)*STEP_NS
        indices = np.searchsorted(sc['ns'], times)
        assert (indices < len(sc['ns'])).all()
        assert np.array_equal(sc['ns'][indices], times)
        points.loc[ix,'power_obs'] = sc['power'][indices]
        if mapping.get('kind') == 'legacy_linear':
            values = power_route.apply_map(curves[turbine], points.loc[ix,'pred'].values)
        else:
            values = predict(curves[turbine], torch.tensor(
                points.loc[ix,'pred'].values, dtype=torch.float64)).numpy()
        points.loc[ix,'power_pred'] = values
    rows = []
    for farm, fg in points.groupby('farm'):
        assert not fg.duplicated(['origin','lead_idx','turbine']).any()
        grouped = fg.groupby(['origin','lead_idx'])
        valid = (grouped.turbine.nunique() == len(STATIC[farm]['turbines'])) & (grouped.power_obs.count() == len(STATIC[farm]['turbines']))
        a = pd.DataFrame({'pred_total':grouped.power_pred.sum()[valid],
                          'label_total':grouped.power_obs.sum()[valid]}).reset_index()
        a['farm'] = farm
        rows.append(a)
    totals = pd.concat(rows, ignore_index=True)
    dest = ROOT/f'D{days}_H{horizon}'
    dest.mkdir(exist_ok=True)
    if method == 'curve_power_backprop':
        control = pd.read_parquet(dest/'curve_only_farm_points.parquet')
        keys = ['farm','origin','lead_idx']
        actual = totals.set_index(keys).sort_index()
        expected = control.set_index(keys).sort_index()
        assert actual.index.equals(expected.index), 'Power scoring populations differ'
        assert np.array_equal(actual.label_total.values, expected.label_total.values)
    totals.to_parquet(dest/f'{method}_farm_points.parquet',index=False)
    score = power_route.score_farm(totals,method,days,horizon)
    (dest/f'{method}_power_score.json').write_text(json.dumps(score,indent=2))


def train(days,horizon,mapping,smoke=False,device='cuda'):
    # Exact training/selection loop and wind checkpoint selection of the old control.
    # The only loss increment is per-unit power MSE with fixed lambda=1.
    trainer = train_lora
    trainer.RUN_ROOT = ROOT
    evaluator = eval_short
    evaluator.RUN_ROOT = ROOT
    original_build = trainer.build_windows
    trainer.build_windows = lambda keys,h,maker: augment(original_build(keys,h,maker),maker,h)
    trainer.make_batches = batches
    trainer.batch_loss = lambda model,base,batch: forward_loss(model,batch,mapping['curves'])
    original_attach = models.attach_lora
    def attach_checked(*args, **kwargs):
        model, report = original_attach(*args, **kwargs)
        def check_gradient(gradient):
            if not torch.isfinite(gradient).all():
                raise RuntimeError('Non-finite gradient in power-backprop training')
            return gradient
        for parameter in model.parameters():
            if parameter.requires_grad:
                parameter.register_hook(check_gradient)
        return model, report
    trainer.attach_lora = attach_checked
    result = trainer.train_cell('chronos2',str(days),horizon,smoke=smoke,device=device)
    if smoke:
        return result
    evaluator.eval_cell('chronos2',str(days),horizon,adapter=True)
    path = ROOT/'eval'/old_name(days,horizon)/'points_val.parquet'
    score_predictions(days,horizon,path,'curve_power_backprop',mapping)
    return result


def probe(mapping):
    set_seed(42)
    maker = WindowMaker('W_NWP_ERROR',432,144)
    windows = train_lora.build_windows(load_keys(ROOT/'manifests/D14_H6','train')[:8],6,maker)
    windows = augment(windows,maker,6)
    b = next(batches(windows,8))
    model = models.load_base_model('chronos2',C.MODELS['chronos2']['snapshot'],device='cpu')
    model,_ = models.attach_lora(model,'chronos2','attn_qkvo',C.SHARED['lora'])
    model.eval()
    ploss = forward_loss(model,b,mapping['curves'],power_only=True)
    ploss.backward()
    grad = sum(float(p.grad.abs().sum()) for p in model.parameters() if p.grad is not None)
    assert grad > 0 and np.isfinite(grad)
    model.zero_grad(set_to_none=True)
    empty = dict(b, power_mask=np.zeros_like(b['power_mask']))
    empty_loss = forward_loss(model,empty,mapping['curves'],power_only=True)
    assert float(empty_loss) == 0
    empty_loss.backward()
    assert all(p.grad is None or not p.grad.any() for p in model.parameters())
    model.zero_grad(set_to_none=True)
    reload_evidence = models.check_update_and_reload(model,'chronos2','attn_qkvo',
        C.MODELS['chronos2']['snapshot'],C.SHARED['lora'],lambda:b,device='cpu',horizon=6)
    checks = {}
    from scipy.interpolate import PchipInterpolator
    for turbine,c in mapping['curves'].items():
        x = torch.linspace(0,c['cutout']-0.001,1000,requires_grad=True)
        values = predict(c,x)
        derivative = torch.autograd.grad(values.sum(),x)[0]
        expected = PchipInterpolator.construct_fast(np.asarray(c['coefficients']),np.asarray(c['x']))(x.detach().numpy())
        assert np.max(np.abs(values.detach().numpy()-expected)) < 0.002
        assert derivative.min() >= -0.002 and torch.isfinite(derivative).all()
        checks[turbine] = {'min_gradient':float(derivative.min()),'n_pairs':c['n_pairs']}
    (ROOT/'preflight.json').write_text(json.dumps({'power_only_gradient_to_lora':grad,
        'loss':float(ploss),'empty_power_mask_loss':float(empty_loss),
        'update_reload':reload_evidence,'curves':checks},indent=2))


if __name__ == '__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('command',choices=['prepare','cell'])
    ap.add_argument('--D',type=int,default=14)
    ap.add_argument('--H',type=int,default=6)
    args=ap.parse_args()
    if args.command == 'prepare':
        power_route.RUN_ROOT = ROOT
        for d in [14,30,90]:
            for h in [6,24,144]:
                mapping=fit(d,h,REFERENCE,ROOT/f'curve_D{d}_H{h}.json')
                score_predictions(d,h,old_root(h)/'eval'/old_name(d,h)/'points_val.parquet','curve_only',mapping)
                score_predictions(d,h,old_root(h)/'eval'/old_name(d,h)/'points_val.parquet',
                                  'original_binned_curve',{'kind':'legacy_linear',
                                  'curves':power_route.fit_power_map(d,h)})
        probe(json.loads((ROOT/'curve_D14_H6.json').read_text()))
    else:
        mapping=json.loads((ROOT/f'curve_D{args.D}_H{args.H}.json').read_text())
        train(args.D,args.H,mapping)

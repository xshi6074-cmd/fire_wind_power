"""Selected-layer adaptation using the established cold-start trainer/evaluator."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import tempfile
import types

# Read at process startup so the active GPU0 cell finishes unchanged.
gpu_map_path = Path(__file__).resolve().parent / 'gpu_map.json'
if gpu_map_path.exists() and '--arm' in sys.argv:
    arm_name = sys.argv[sys.argv.index('--arm') + 1]
    gpu_map = json.loads(gpu_map_path.read_text())
    if arm_name in gpu_map:
        os.environ['CUDA_VISIBLE_DEVICES'] = str(gpu_map[arm_name])
        status_path = gpu_map_path.parent / ('status_' + arm_name + '.json')
        if status_path.exists():
            status = json.loads(status_path.read_text())
            status['gpu'] = gpu_map[arm_name]
            temporary = status_path.with_suffix('.gpu.tmp')
            temporary.write_text(json.dumps(status, indent=2))
            temporary.replace(status_path)

import torch

LEGACY = Path(os.environ['KP_LEGACY_CODE'])
sys.path.insert(0, str(LEGACY))
from fm_finetune import configs as C, models
from fm_finetune.train import make_batches

ARMS = ('joint_lora', 'qkvo_full', 'output_full', 'joint_full')


def attach(model, base, arm, cfg):
    attention = models.resolve_targets(model, base, 'attn_qkvo')
    output = models.resolve_targets(model, base, 'out_proj')
    targets = output if arm == 'output_full' else attention
    if arm.startswith('joint'):
        targets = attention + output
    if arm == 'joint_lora':
        from peft import LoraConfig, get_peft_model
        model = get_peft_model(model, LoraConfig(
            r=cfg['r'], lora_alpha=cfg['alpha'], lora_dropout=cfg['dropout'],
            bias=cfg['bias'], target_modules=targets))
    else:
        model.requires_grad_(False)
        for name in targets:
            model.get_submodule(name).requires_grad_(True)
    names = [n for n, p in model.named_parameters() if p.requires_grad]
    assert names
    model._scope_arm = arm
    model._scope_names = names
    return model, {'matched_modules': targets, 'n_matched': len(targets),
                   'trainable_names': names,
                   'trainable_params': sum(p.numel() for p in model.parameters() if p.requires_grad),
                   'frozen_params': sum(p.numel() for p in model.parameters() if not p.requires_grad)}


def save(model, folder):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    if model._scope_arm == 'joint_lora':
        model.save_pretrained(folder)
    else:
        torch.save({n: p.detach().cpu() for n, p in model.named_parameters()
                    if p.requires_grad}, folder / 'selected_weights.pt')
    (folder / 'scope.json').write_text(json.dumps(
        {'arm': model._scope_arm, 'trainable_names': model._scope_names}, indent=2))


def load(model, folder):
    folder = Path(folder)
    meta = json.loads((folder / 'scope.json').read_text())
    if meta['arm'] == 'joint_lora':
        from peft import PeftModel
        return PeftModel.from_pretrained(model, folder)
    weights = torch.load(folder / 'selected_weights.pt', map_location='cpu', weights_only=True)
    assert set(weights) == set(meta['trainable_names'])
    params = dict(model.named_parameters())
    with torch.no_grad():
        for name, value in weights.items():
            params[name].copy_(value)
    return model


def reload_check(model, base, arm, snapshot, cfg, make_batch, device='cuda', horizon=6):
    model.eval()
    batch = make_batch()
    before = models.predict_windows(model, base, [batch], device, horizon=horizon)
    with tempfile.TemporaryDirectory() as tmp:
        save(model, tmp)
        fresh = load(models.load_base_model(base, snapshot, device=device), tmp)
        fresh.eval()
        after = models.predict_windows(fresh, base, [batch], device, horizon=horizon)
    import numpy as np
    delta = float(np.max(np.abs(np.asarray(before)[:, :horizon] - np.asarray(after)[:, :horizon])))
    assert delta <= 1e-4, delta
    return {'reload_max_abs_diff': delta}


def load_entry(filename, arm):
    """Pin the reused entry point and change only adaptation/checkpoint hooks."""
    path = LEGACY / 'coldstart' / filename
    source = path.read_text()
    digest = hashlib.sha256(source.encode()).hexdigest()
    source = source.replace('ARM = "attn_qkvo"', 'ARM = ' + repr(arm))
    if filename == 'train_lora.py':
        source = source.replace('peft_model.save_pretrained(out_dir / "best_adapter")',
                                'scope_save(peft_model, out_dir / "best_adapter")')
        source = source.replace('opt.step()', 'scope_finite(peft_model)\n                opt.step()', 1)
        # The partial-epoch flush has a different indentation.
        marker = '            opt.step()\n            opt.zero_grad'
        source = source.replace(marker, '            scope_finite(peft_model)\n' + marker)
    else:
        old = '''        from peft import PeftModel
        model = PeftModel.from_pretrained(
            model, RUN_ROOT / "runs" /'''
        assert old in source
        source = source.replace(old, '''        model = scope_load(
            model, RUN_ROOT / "runs" /''')
    module = types.ModuleType('scope_entry')
    module.__file__ = str(path)
    module.scope_save = save
    module.scope_load = load
    module.scope_finite = finite_gradients
    exec(compile(source, str(path), 'exec'), module.__dict__)
    module.attach_lora = attach
    module.check_update_and_reload = reload_check
    return module, digest


def finite_gradients(model):
    for name, p in model.named_parameters():
        if p.grad is not None and not torch.isfinite(p.grad).all():
            raise RuntimeError('Non-finite gradient: ' + name)


def preflight(arm, root):
    from coldstart.arm_blocks import make_window_maker
    from coldstart.manifest import load_keys
    entry, _ = load_entry('train_lora.py', arm)
    maker = make_window_maker(None, 'original', stage='train')
    keys = load_keys(root / 'manifests/D14_H6', 'train')[:8]
    windows = entry.build_windows(keys, 6, maker)
    batch = next(make_batches(windows, 8))
    model, report = attach(models.load_base_model('chronos2', C.MODELS['chronos2']['snapshot'], device='cuda'),
                           'chronos2', arm, C.SHARED['lora'])
    before = {n: p.detach().clone() for n, p in model.named_parameters() if p.requires_grad}
    frozen = {n: hashlib.sha256(p.detach().cpu().numpy().tobytes()).hexdigest()
              for n, p in model.named_parameters() if not p.requires_grad}
    model.train()
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-5)
    loss = models.batch_loss(model, 'chronos2', batch)
    assert torch.isfinite(loss)
    loss.backward()
    finite_gradients(model)
    opt.step()
    updated = [n for n, p in model.named_parameters() if n in before and not torch.equal(p, before[n])]
    assert updated
    if arm.startswith('joint'):
        assert any('self_attention' in n for n in updated)
        assert any('output_patch_embedding.output_layer' in n for n in updated)
    for n, p in model.named_parameters():
        if n in frozen:
            assert p.grad is None
            assert hashlib.sha256(p.detach().cpu().numpy().tobytes()).hexdigest() == frozen[n]
    evidence = reload_check(model, 'chronos2', arm, C.MODELS['chronos2']['snapshot'],
                            C.SHARED['lora'], lambda: batch)
    report.update(evidence, updated_parameters=updated, loss=float(loss))
    (root / ('preflight_' + arm + '.json')).write_text(json.dumps(report, indent=2))


if __name__ == '__main__':
    ap = argparse.ArgumentParser()
    ap.add_argument('--arm', choices=ARMS, required=True)
    ap.add_argument('--D', default='14')
    ap.add_argument('--H', type=int, default=6)
    ap.add_argument('--preflight', action='store_true')
    args = ap.parse_args()
    root = Path(os.environ['KP_COLD_RUN_ROOT'])
    if args.preflight:
        preflight(args.arm, root)
    else:
        trainer, sha = load_entry('train_lora.py', args.arm)
        trainer.train_cell('chronos2', args.D, args.H)
        torch.cuda.empty_cache()
        evaluator, _ = load_entry('eval_short.py', args.arm)
        evaluator.eval_cell('chronos2', args.D, args.H, adapter=True)

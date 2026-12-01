"""Run workbook M-tier covariates through native frozen model interfaces."""
import argparse
import atexit
import gc
import json
import shutil
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / '.gpu_deps'))
for source in ['timestral-a534bdbd', 'timesfm-918df02c']:
    sys.path.insert(0, str(ROOT / 'third_party' / source / 'src'))
import numpy as np
import pandas as pd
import torch
from filelock import FileLock
from run_comparison import Adapter, LEVELS, MODELS, parameter_hash, qcolumn
from prepare_multivariate import OUT, OLD, sha, write_json


class MultivariateAdapter:
    def __init__(self, name, batch_size, device, allow_negative_target=False):
        self.name, self.batch_size = name, batch_size
        self.allow_negative_target = allow_negative_target
        if name == 'TimesFM-3.0':
            from timesfm3 import TimesFM3Forecaster
            self.forecaster = TimesFM3Forecaster.from_pretrained(str(ROOT / 'models/timesfm-3.0-pytorch'),
                                      device=device, per_core_batch_size=batch_size, local_files_only=True)
            self.levels = [.1, .2, .3, .4, .5, .6, .7, .8, .9]
        else:
            original = Adapter(name, batch_size, device)
            self.forecaster, self.levels = original.forecaster, original.levels
        self.model = self.forecaster.model
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)

    def predict(self, target, past, known, past_names, known_names):
        with torch.inference_mode():
            if self.name == 'Chronos-2':
                n = target.shape[-1]
                items = [{'target': target[i],
                          'past_covariates': {**{k: past[i, j] for j, k in enumerate(past_names)},
                                              **{k: known[i, j, :n] for j, k in enumerate(known_names)}},
                          'future_covariates': {k: known[i, j, n:] for j, k in enumerate(known_names)}}
                         for i in range(len(target))]
                # Chronos counts target + covariate rows, not independent forecast origins.
                native_rows = self.batch_size * (1 + past.shape[1] + known.shape[1])
                outputs, _ = self.forecaster.predict_quantiles(items, prediction_length=144,
                                        quantile_levels=self.levels, batch_size=native_rows, cross_learning=False)
                result = np.stack([x.squeeze(0).cpu().numpy() for x in outputs])
            elif self.name.startswith('Timestral'):
                outputs = self.forecaster.forecast(target, prediction_length=144, past_covariates=past,
                              known_covariates=known, symmetric_averaging=True, clip_nonnegative=not self.allow_negative_target)
                indices = [outputs.quantile_levels.index(q) for q in self.levels]
                result = outputs.quantiles[:, 0, :, indices].cpu().numpy()
            else:
                outputs = list(self.forecaster.predict_batch(list(target), horizon=144,
                          past_only_covariates=list(past), past_future_covariates=list(known),
                          return_quantiles=True, use_symmetric_averaging=True, make_positive=not self.allow_negative_target,
                          sort_quantiles=True, use_znorm=False, padding_mode='none'))
                result = np.stack([x.quantiles for x in outputs])
        assert result.shape == (len(target), 144, len(self.levels)), result.shape
        assert np.isfinite(result).all(), 'Do not silently remove a failed forecast'
        return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', choices=MODELS, required=True)
    parser.add_argument('--batch-size', type=int, default=4)
    parser.add_argument('--turbine', type=int, action='append')
    parser.add_argument('--history', type=int, action='append')
    parser.add_argument('--max-origins', type=int)
    parser.add_argument('--device', choices=['cpu', 'cuda'])
    parser.add_argument('--threads', type=int, default=4)
    parser.add_argument('--static', action='store_true')
    args = parser.parse_args()
    experiment = ROOT / 'outputs/static_encoded_seasonal_v1' if args.static else OUT
    if args.static and (experiment / 'excluded_from_benchmark.json').exists():
        raise RuntimeError('This static-constant encoding failed information-retention checks; preserve it as diagnostics rather than a valid native M+S benchmark.')
    torch.set_num_threads(args.threads)
    torch.manual_seed(42)
    device = args.device or ('cuda' if torch.cuda.is_available() else 'cpu')
    if device == 'cuda':
        torch.backends.fp32_precision = 'ieee'
        torch.backends.cuda.matmul.fp32_precision = 'ieee'
    manifest = json.loads((experiment / 'input_manifest.json').read_text(encoding='utf-8'))
    groups = [g for g in manifest['groups'] if (not args.turbine or g['turbine'] in args.turbine)
              and (not args.history or g['history_days'] in args.history)]
    run_dir = experiment / args.model
    if args.max_origins:
        run_dir = experiment / 'smoke' / args.model
    run_dir.mkdir(parents=True, exist_ok=True)
    lock = FileLock(str(run_dir / '.worker.lock'))
    lock.acquire()
    atexit.register(lock.release)
    existing_runtime = run_dir / 'runtime.json'
    if existing_runtime.exists() and not (args.history or args.turbine or args.max_origins):
        saved_runtime = json.loads(existing_runtime.read_text())
        if not saved_runtime['filtered_scope'] and saved_runtime['groups_completed'] == len(groups):
            for group in groups:
                cached = run_dir / f'{group["key"]}.parquet'
                receipt = json.loads(cached.with_suffix('.json').read_text())
                assert receipt['input_sha256'] == group['input_sha256'] and receipt['sha256'] == sha(cached)
            print(f'{args.model}: all {len(groups)} groups already completed and hashes verified', flush=True)
            return
    started = time.monotonic()
    adapter = MultivariateAdapter(args.model, args.batch_size, device)
    before = parameter_hash(adapter.model)
    old_runtime = json.loads((OLD / args.model / 'runtime.json').read_text())
    assert before == old_runtime['parameter_sha256_before']
    checks = []
    completed = []
    for group in groups:
        path = experiment / group['input_path']
        assert sha(path) == group['input_sha256']
        output = run_dir / f'{group["key"]}.parquet'
        receipt = output.with_suffix('.json')
        cpu_reference = None
        if output.exists() and receipt.exists():
            record = json.loads(receipt.read_text())
            assert record['input_sha256'] == group['input_sha256'] and record['sha256'] == sha(output)
            record.setdefault('batch_size', 16 if record['device'] == 'cpu' else 32)
            if record['device'] == 'cpu' and device == 'cuda' and not existing_runtime.exists():
                reference_dir = run_dir / 'cpu_reference'
                reference_dir.mkdir(exist_ok=True)
                shutil.copy2(output, reference_dir / output.name)
                cpu_reference = pd.read_parquet(output)
            else:
                completed.append(record)
                continue
        begin = time.monotonic()
        with np.load(path) as data:
            count = min(args.max_origins or len(data['origins']), len(data['origins']))
            y, past, known, truth, origins = [data[k][:count] for k in ['histories', 'past', 'known', 'actual', 'origins']]
            pn, kn = data['past_names'].tolist(), data['known_names'].tolist()
        predictions = []
        for start in range(0, count, args.batch_size):
            end = start + args.batch_size
            prediction = adapter.predict(y[start:end], past[start:end], known[start:end], pn, kn)
            # Independence of forecast origins must survive batching with covariates.
            if start == 0 and not checks:
                single = adapter.predict(y[:1], past[:1], known[:1], pn, kn)
                np.testing.assert_allclose(single[0], prediction[0], rtol=2e-4, atol=.01)
                checks.append({'group': group['key'], 'single_vs_batch_max_abs': float(np.abs(single[0] - prediction[0]).max())})
                # The displayed failure case must also respond to actual known covariates.
            predictions.append(prediction)
        values = np.concatenate(predictions)
        cpu_delta = None
        if cpu_reference is not None:
            cols = [qcolumn(q) for q in adapter.levels]
            reference_values = cpu_reference[cols].to_numpy().reshape(values.shape)
            np.testing.assert_allclose(values, reference_values, rtol=2e-4, atol=.01)
            cpu_delta = float(np.abs(values-reference_values).max())
        issue = np.repeat(origins, 144)
        step = np.tile(np.arange(1, 145), count)
        frame = pd.DataFrame({'origin': pd.to_datetime(issue, utc=True),
                  'timestamp': pd.to_datetime(issue + step * 600 * 10**9, utc=True),
                  'lead_step': step, 'actual': truth.ravel(),
                  **{qcolumn(q): values[:, :, j].ravel() for j, q in enumerate(adapter.levels)}})
        frame.to_parquet(output, index=False)
        record = {'key': group['key'], 'input_sha256': group['input_sha256'], 'sha256': sha(output),
                  'origins': count, 'seconds': time.monotonic() - begin, 'device': device, 'batch_size': args.batch_size}
        if cpu_delta is not None:
            record['full_CPU_GPU_max_abs'] = cpu_delta
        write_json(receipt, record)
        completed.append(record)
        write_json(run_dir / 'progress.json', {'model': args.model, 'completed': completed})
        if len(completed) % 8 == 0 or len(completed) == len(groups):
            print(f'{args.model} {len(completed)}/{len(groups)} {group["key"]} {record["seconds"]:.1f}s', flush=True)
    after = parameter_hash(adapter.model)
    assert before == after
    write_json(run_dir / 'runtime.json', {'model': args.model, 'group': 'M+S_encoded' if args.static else 'M', 'device': device,
               'parameters': sum(p.numel() for p in adapter.model.parameters()), 'levels': adapter.levels,
               'parameter_sha256_before': before, 'parameter_sha256_after': after,
               'seconds': time.monotonic() - started, 'batch_size': args.batch_size, 'checks': checks,
               'groups_completed': len(completed), 'forecasts': sum(x['origins'] for x in completed),
               'prediction_devices': {d: sum(x['device'] == d for x in completed) for d in {x['device'] for x in completed}},
               'batch_sizes_used': sorted({x.get('batch_size', 16 if x['device'] == 'cpu' else 32) for x in completed}),
               'filtered_scope': bool(args.history or args.turbine or args.max_origins),
               'numerics': 'FP32 weights and IEEE FP32 arithmetic; TF32 disabled',
               'protocol_sha256': sha(experiment / 'protocol.json')})
    del adapter
    gc.collect()
    if device == 'cuda':
        torch.cuda.empty_cache()


if __name__ == '__main__':
    main()

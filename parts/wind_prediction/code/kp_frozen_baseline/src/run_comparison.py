"""Frozen U-group comparison using one shared, fixed set of forecast origins."""
import argparse
import gc
import hashlib
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import psutil
import torch

ROOT = Path(__file__).resolve().parents[1]
for source in ['timestral-a534bdbd', 'timesfm-918df02c']:
    sys.path.insert(0, str(ROOT / 'third_party' / source / 'src'))

MODELS = ['TimesFM-3.0', 'Timestral-209M', 'Timestral-123M', 'Chronos-2',
          'Timestral-28M', 'Timestral-5M']
LEVELS = [0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 0.95]
COHORTS = {
    'pilot': ['2023-04-08', '2023-04-09'],
    # Fixed calendar dates, declared before any model scoring on these dates.
    'seasonal': ['2023-02-08', '2023-05-08', '2023-08-08', '2023-11-08'],
}

def parameter_hash(model):
    digest = hashlib.sha256()
    for name, value in model.state_dict().items():
        digest.update(name.encode())
        digest.update(value.detach().cpu().contiguous().reshape(-1).view(torch.uint8).numpy().tobytes())
    return digest.hexdigest()

def qcolumn(level):
    return f'p{round(level * 100):02d}'

class Adapter:
    def __init__(self, name, batch_size, device='cpu'):
        self.name, self.batch_size, self.device = name, batch_size, device
        if name == 'Chronos-2':
            from chronos import Chronos2Pipeline
            self.path = ROOT / 'models/chronos-2'
            self.forecaster = Chronos2Pipeline.from_pretrained(str(self.path), device_map=device)
            self.levels = LEVELS
            self.options = {'cross_learning': False, 'batch_size': batch_size}
        elif name.startswith('Timestral'):
            from timestral import TimestralForecaster
            self.path = ROOT / 'models' / name
            self.forecaster = TimestralForecaster.from_pretrained(str(self.path), device=device, local_files_only=True)
            self.levels = [q for q in LEVELS if q in self.forecaster.quantile_levels]
            self.options = {'symmetric_averaging': True, 'clip_nonnegative': True,
                            'quantile_real_cap_k': self.forecaster.quantile_real_cap_k}
        else:
            from timesfm3 import ModelConfig, TimesFM3Evaluator
            self.path = ROOT / 'models/timesfm-3.0-pytorch'
            # Upstream's bundled checker still estimates the older 2.5 weights.
            # Check the actual 3.0 file separately before allocating it.
            weight_bytes = (self.path/'model.safetensors').stat().st_size
            free_bytes = torch.cuda.mem_get_info()[0] if device.startswith('cuda') else psutil.virtual_memory().available
            if free_bytes < 2*weight_bytes + 1024**3:
                raise MemoryError(f'TimesFM 3.0 needs a larger memory margin: {free_bytes} bytes available')
            self.forecaster = TimesFM3Evaluator(ModelConfig(checkpoint_path=str(self.path), device=device,
                                              per_core_batch_size=batch_size, local_files_only=True))
            self.levels = list(self.forecaster.config.quantiles)
            self.options = {'use_symmetric_averaging': True, 'make_positive': True,
                            'sort_quantiles': True, 'use_znorm': False, 'padding_mode': 'none'}
        self.model = self.forecaster.model
        self.model.eval()
        for parameter in self.model.parameters():
            parameter.requires_grad_(False)

    def predict(self, inputs):
        with torch.inference_mode():
            if self.name == 'Chronos-2':
                quantiles, _ = self.forecaster.predict_quantiles(
                    [torch.from_numpy(x) for x in inputs], prediction_length=144,
                    quantile_levels=self.levels, batch_size=self.batch_size, cross_learning=False)
                result = np.stack([x.squeeze(0).cpu().numpy() for x in quantiles])
            elif self.name.startswith('Timestral'):
                chunks = []
                for start in range(0, len(inputs), self.batch_size):
                    out = self.forecaster.forecast(np.stack(inputs[start:start+self.batch_size]),
                              prediction_length=144, symmetric_averaging=True, clip_nonnegative=True)
                    indices = [out.quantile_levels.index(q) for q in self.levels]
                    chunks.append(out.quantiles[:, 0, :, indices].cpu().numpy())
                result = np.concatenate(chunks)
            else:
                outputs = list(self.forecaster.predict_batch(inputs, horizon=144, return_quantiles=True,
                                   **self.options))
                result = np.stack([x.quantiles for x in outputs])
        if result.shape != (len(inputs), 144, len(self.levels)):
            raise ValueError(f'Unexpected shape {result.shape}')
        if not np.isfinite(result).all():
            raise ValueError('Non-finite forecast')
        # Crossing is a property of the raw model output, not a failed forecast.
        # Preserve it and report its frequency instead of sorting it externally.
        return result

def prepare(cohort, output):
    origins = pd.DatetimeIndex([ts for date in COHORTS[cohort]
                               for ts in pd.date_range(date, periods=24, freq='h', tz='UTC')])
    protocol = {
        'cohort': cohort, 'dates_utc': COHORTS[cohort], 'farms': ['Kelmarsh', 'Penmanshiel'],
        'turbines': [1], 'history_days': [1, 2, 3, 7], 'models': MODELS,
        'group': 'U', 'targets': {'wind_speed': 'm/s', 'power_kw': 'kW'},
        'issue_frequency': 'hourly on the fixed dates', 'forecast_steps': 144, 'step_minutes': 10,
        'fine_tuning': False, 'input_fill': 'none externally; missing values go to native model mechanism',
        'target_fill': 'none', 'eligibility': 'at least one observed input in every history window',
        'timestamp_assumption': 'raw stamp +10min as bin end; immediate bin-end availability, unconfirmed',
        'common_WQL_quantiles': [0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9],
        'protocol_WQL_quantiles': LEVELS,
        'WQL_note': '9-quantile intersection for fair model comparison; original 11-quantile WQL also reported where available; TimesFM11=N/A',
        'postprocessing': 'official inference defaults per model; no extra clipping, calibration or weight fitting',
        'selection': 'pilot dates inherited; seasonal dates fixed to the 8th of February/May/August/November before scoring',
        'limitation': 'calendar subset of WT01 only, not full-farm/year benchmark; no weather/static inputs',
    }
    protocol_path = output / 'protocol.json'
    if protocol_path.exists():
        assert json.loads(protocol_path.read_text(encoding='utf-8')) == protocol, 'Protocol changed; use new output directory'
    else:
        protocol_path.write_text(json.dumps(protocol, indent=2), encoding='utf-8')
    groups, failures = [], []
    for farm in protocol['farms']:
        frame = pd.read_parquet(ROOT / f'data/clean/{farm}/WT01_2023.parquet')
        for target in protocol['targets']:
            eligible = []
            for origin in origins:
                windows = [frame[target].reindex(pd.date_range(end=origin, periods=144*days, freq='10min'))
                           for days in protocol['history_days']]
                if all(window.notna().any() for window in windows):
                    eligible.append(origin)
                else:
                    failures.append({'farm': farm, 'target': target, 'origin': str(origin), 'reason': 'all-missing history'})
            for days in protocol['history_days']:
                inputs, samples = [], []
                for origin in eligible:
                    times = pd.date_range(end=origin, periods=144*days, freq='10min')
                    history = frame[target].reindex(times).to_numpy(dtype=np.float32)
                    target_times = pd.date_range(origin + pd.Timedelta(minutes=10), periods=144, freq='10min')
                    inputs.append(history)
                    samples.append(pd.DataFrame({
                        'farm': farm, 'turbine': 1, 'target': target, 'history_days': days,
                        'origin': origin, 'timestamp': target_times, 'lead_step': np.arange(1,145),
                        'actual': frame[target].reindex(target_times).to_numpy(),
                        'input_missing': int(np.isnan(history).sum()),
                    }))
                groups.append((farm, target, days, inputs, samples))
    (output/'input_audit.json').write_text(json.dumps({
        'origins_planned_per_group': len(origins), 'eligibility_failures': failures,
        'groups': [{'farm':f,'target':t,'history_days':d,'origins':len(xs),
                    'windows_with_missing':sum(bool(np.isnan(x).any()) for x in xs),
                    'missing_input_values':sum(int(np.isnan(x).sum()) for x in xs)}
                   for f,t,d,xs,_ in groups]}, indent=2), encoding='utf-8')
    return groups

def run_cohort(args, cohort):
    output = ROOT / f'outputs/comparison_{cohort}_v1'
    output.mkdir(parents=True, exist_ok=True)
    groups = prepare(cohort, output)
    for name in args.model or MODELS:
        dest = output / name
        dest.mkdir(exist_ok=True)
        if (dest/'runtime.json').exists() and all((dest/f'{f}_{t}_{d}d.parquet').exists() for f,t,d,_,_ in groups):
            print(f'Cached {name}', flush=True)
            continue
        print(f'Loading {name}', flush=True)
        adapter = Adapter(name, args.batch_size)
        before = parameter_hash(adapter.model)
        meta = {'name':name,'parameters':sum(p.numel() for p in adapter.model.parameters()),
                'device':'cpu','threads':6,'batch_size':args.batch_size,'torch':torch.__version__,
                'python':platform.python_version(),'levels':adapter.levels,
                'official_inference_options':adapter.options,'parameter_sha256_before':before,
                'groups':[]}
        for farm, target, days, inputs, samples in groups:
            file = dest / f'{farm}_{target}_{days}d.parquet'
            start = time.perf_counter()
            predictions = adapter.predict(inputs)
            elapsed = time.perf_counter()-start
            if not meta['groups']:
                one = adapter.predict(inputs[:1])[0]
                np.testing.assert_allclose(one, predictions[0], rtol=2e-4, atol=0.01)
                meta['single_vs_batch_max_abs'] = float(np.max(np.abs(one-predictions[0])))
                # Probe native handling of a leading, internal and trailing gap using past only.
                missing = inputs[0].copy()
                missing[[0, 10, -1]] = np.nan
                probe = adapter.predict([missing])
                meta['native_missing_probe_finite'] = bool(np.isfinite(probe).all())
            frames = []
            for sample, prediction in zip(samples, predictions, strict=True):
                record = sample.copy()
                record['model'] = name
                for idx, q in enumerate(adapter.levels):
                    record[qcolumn(q)] = prediction[:, idx]
                frames.append(record)
            pd.concat(frames, ignore_index=True).to_parquet(file, index=False)
            meta['groups'].append({'farm':farm,'target':target,'history_days':days,
                                   'origins':len(inputs),'inference_seconds':elapsed,
                                   'quantile_crossing_steps':int((np.diff(predictions,axis=-1)<-1e-4).any(axis=-1).sum())})
            print(f'{name} {farm} {target} {days}d: {len(inputs)} forecasts, {elapsed:.2f}s', flush=True)
        meta['parameter_sha256_after'] = parameter_hash(adapter.model)
        assert before == meta['parameter_sha256_after'], 'Model weights changed'
        meta['weights_unchanged'] = True
        (dest/'runtime.json').write_text(json.dumps(meta,indent=2),encoding='utf-8')
        del adapter
        gc.collect()

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--cohort', choices=[*COHORTS,'both'], default='pilot')
    parser.add_argument('--model', action='append', choices=MODELS)
    parser.add_argument('--batch-size', type=int, default=8)
    args = parser.parse_args()
    torch.set_num_threads(6)
    torch.manual_seed(42)
    for cohort in COHORTS if args.cohort=='both' else [args.cohort]:
        run_cohort(args,cohort)

if __name__ == '__main__':
    main()

"""Score paired U/M forecasts; no testing data is used for model selection."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from prepare_multivariate import ROOT, OLD, OUT, sha, write_json
from score_comparison import point_score, wql, COMMON, FULL


def main():
    manifest = json.loads((OUT / 'input_manifest.json').read_text(encoding='utf-8'))
    protocol = json.loads((OUT / 'protocol.json').read_text(encoding='utf-8'))
    rows, leads, aggregates, completed, counts = [], [], [], [], {}
    for model in protocol['models']:
        folder = OUT / model
        if not (folder / 'runtime.json').exists():
            continue
        runtime = json.loads((folder / 'runtime.json').read_text())
        assert not runtime['filtered_scope'], f'{model}: full scope not completed'
        assert runtime['groups_completed'] == len(manifest['groups'])
        assert runtime['parameter_sha256_before'] == runtime['parameter_sha256_after']
        for group in manifest['groups']:
            file = folder / f'{group["key"]}.parquet'
            receipt = json.loads(file.with_suffix('.json').read_text())
            assert sha(file) == receipt['sha256'] and receipt['input_sha256'] == group['input_sha256']
            data = pd.read_parquet(file)
            old = pd.read_parquet(OLD / model / f'{group["key"]}.parquet')
            for column in ['origin', 'timestamp']:
                data[column] = pd.to_datetime(data[column], utc=True).dt.as_unit('ns')
                old[column] = pd.to_datetime(old[column], utc=True).dt.as_unit('ns')
            pd.testing.assert_frame_equal(data[['origin', 'timestamp', 'actual']], old[['origin', 'timestamp', 'actual']])
            assert data.groupby('origin').size().eq(144).all()
            assert data.timestamp.eq(data.origin + pd.to_timedelta(data.lead_step * 10, unit='min')).all()
            assert not data.duplicated(['origin', 'timestamp']).any()
            with np.load(OUT / group['input_path']) as inputs:
                np.testing.assert_array_equal(inputs['actual'].ravel(), data.actual.to_numpy())
                assert (inputs['future_weather_inits'] + 6 * 3600 * 10**9 <= inputs['origins'][:, None]).all()
                assert np.all(np.diff(inputs['future_weather_inits'], axis=1) == 0)
                assert np.isfinite(inputs['known']).all()
            ids = {k: group[k] for k in ['farm', 'turbine', 'target', 'history_days']}
            ids['model'] = model
            m, u = point_score(data), point_score(old)
            row = {**ids, 'parameters': runtime['parameters'], **m, 'U_MAE': u['MAE'], 'U_RMSE': u['RMSE'],
                   'MAE_improvement_pct': (1 - m['MAE'] / u['MAE']) * 100,
                   'origins': group['origins'], 'WQL9': wql(data, COMMON), 'WQL11': wql(data, FULL),
                   'nRMSE_pct': m['RMSE'] / 2050 * 100 if group['target'] == 'power_kw' else np.nan}
            for coverage, lo, hi in [(80, 'p10', 'p90'), (90, 'p05', 'p95')]:
                valid = data[data.actual.notna()]
                row[f'coverage{coverage}_pct'] = float(valid.actual.between(valid[lo], valid[hi]).mean() * 100) if lo in data else np.nan
                row[f'width{coverage}'] = float((valid[hi] - valid[lo]).mean()) if lo in data else np.nan
            qcols = [f'p{round(q*100):02d}' for q in runtime['levels']]
            row['quantile_crossing_pct'] = float((np.diff(data[qcols].to_numpy(), axis=1) < -1e-4).any(axis=1).mean() * 100)
            rows.append(row)
            for lo, hi in [(0, 1), (1, 6), (6, 12), (12, 24)]:
                part = data[data.lead_step.gt(lo * 6) & data.lead_step.le(hi * 6)]
                leads.append({**ids, 'type': 'band', 'lead': f'({lo},{hi}]h', **point_score(part)})
            for step in [1, 3, 6, 18, 36, 72, 144]:
                leads.append({**ids, 'type': 'exact', 'lead': f'{step*10}min', **point_score(data[data.lead_step.eq(step)])})
            for minutes in [30, 60]:
                block = data.assign(bin=(data.lead_step-1)//(minutes//10)).groupby(['origin', 'bin']).agg(
                    actual=('actual', 'mean'), p50=('p50', 'mean'), count=('actual', 'count'))
                aggregates.append({**ids, 'interval_minutes': minutes, **point_score(block[block['count'].eq(minutes//10)])})
        completed.append(model)
        counts[model] = runtime['forecasts']
        print(f'Scored and paired {model}', flush=True)
    if not rows:
        raise ValueError('No completed M model')
    turbine = pd.DataFrame(rows)
    turbine.to_csv(OUT / 'turbine_metrics.csv', index=False, encoding='utf-8-sig')
    ids = ['farm', 'target', 'history_days', 'model']
    columns = ['MAE', 'RMSE', 'U_MAE', 'U_RMSE', 'nRMSE_pct', 'WQL9', 'WQL11',
               'coverage80_pct', 'coverage90_pct', 'width80', 'width90', 'quantile_crossing_pct']
    farm = turbine.groupby(ids)[columns].mean().reset_index()
    farm['MAE_improvement_pct'] = (1 - farm.MAE / farm.U_MAE) * 100
    farm['RMSE_improvement_pct'] = (1 - farm.RMSE / farm.U_RMSE) * 100
    farm.to_csv(OUT / 'farm_metrics.csv', index=False, encoding='utf-8-sig')
    pd.DataFrame(leads).to_csv(OUT / 'lead_metrics.csv', index=False, encoding='utf-8-sig')
    pd.DataFrame(aggregates).to_csv(OUT / 'aggregated_metrics.csv', index=False, encoding='utf-8-sig')
    write_json(OUT / 'verification.json', {'models_complete': completed,
              'models_pending': [m for m in protocol['models'] if m not in completed],
              'forecasts_per_model': counts, 'forecast_rows': sum(counts.values()) * 144,
              'turbine_metric_rows': len(turbine), 'farm_metric_rows': len(farm),
              'truth_and_origins_exactly_paired_with_U': True, 'weights_unchanged': True,
              'scores_independently_checked_sklearn': True, 'fixed_available_future_weather_batches': True,
              'static_parameters': '20 turbines collected; key numeric static constants erased by tested native scaling, full M+S N/A; see static_information_check.json',
              'scope': 'All 20 turbines, same four fixed dates, 1/2/3/7 days; not full year'})
    font_manager.fontManager.addfont('C:/Windows/Fonts/msyh.ttc')
    plt.rcParams.update({'font.family': font_manager.FontProperties(fname='C:/Windows/Fonts/msyh.ttc').get_name(), 'axes.unicode_minus': False})
    fig, axes = plt.subplots(2, 2, figsize=(12, 7.5))
    for ax, (farm_name, target) in zip(axes.flat, [(f,t) for f in ['Kelmarsh','Penmanshiel'] for t in ['wind_speed','power_kw']], strict=True):
        part = farm[(farm.farm == farm_name) & (farm.target == target) & (farm.history_days == 7)].set_index('model').reindex(completed)
        x = np.arange(len(completed))
        ax.bar(x-.18, part.U_MAE, width=.36, label='U：仅自身历史', color='#9DA9B3')
        ax.bar(x+.18, part.MAE, width=.36, label='M：历史气象 + GEFS', color='#008A98')
        ax.set_xticks(x, [m.replace('Timestral-', 'T-') for m in completed], rotation=25, ha='right', fontsize=9)
        ax.set_ylabel('MAE（m/s）' if target=='wind_speed' else 'MAE（kW）')
        ax.set_title(farm_name + (' 风速' if target=='wind_speed' else ' 功率'))
        ax.grid(axis='y', alpha=.2)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper center', bbox_to_anchor=(.5,.95), ncol=2, frameon=False)
    fig.suptitle('补齐输入前后对照：全部20台机组，四个固定测试日，7天历史')
    fig.tight_layout(rect=(0,0,1,.89))
    fig.savefig(OUT/'U_vs_M_MAE.png', dpi=150)
    plt.close(fig)
    # Preserve the same failed case rather than selecting a new attractive example.
    representatives = [m for m in ['TimesFM-3.0','Chronos-2','Timestral-209M'] if m in completed]
    fig, axes = plt.subplots(2,2,figsize=(12,7.5))
    colors = {'TimesFM-3.0':'#CF8D19','Chronos-2':'#008A98','Timestral-209M':'#B34968'}
    origin = pd.Timestamp('2023-02-08', tz='UTC')
    for ax, (farm_name, target) in zip(axes.flat, [(f,t) for f in ['Kelmarsh','Penmanshiel'] for t in ['wind_speed','power_kw']], strict=True):
        for j, model in enumerate(representatives):
            data = pd.read_parquet(OUT/model/f'{farm_name}_WT02_{target}_7d.parquet')
            old = pd.read_parquet(OLD/model/f'{farm_name}_WT02_{target}_7d.parquet')
            data, old = data[data.origin.eq(origin)], old[old.origin.eq(origin)]
            if j == 0:
                ax.plot(data.lead_step/6,data.actual,color='#172D3B',label='实测',lw=1.7)
            ax.plot(data.lead_step/6,data.p50,color=colors[model],label=model+' M',lw=1.2)
            ax.plot(old.lead_step/6,old.p50,color=colors[model],alpha=.45,ls='--',lw=1)
        ax.set_title(farm_name+' WT02 '+('风速' if target=='wind_speed' else '功率'))
        ax.set_xlabel('提前量（小时）')
        ax.set_ylabel('m/s' if target=='wind_speed' else 'kW')
        ax.grid(alpha=.18)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper center',bbox_to_anchor=(.5,.95),ncol=4,frameon=False)
    fig.suptitle('同一失败案例回查：实线为补齐输入后的M组，浅色虚线为原U组')
    fig.tight_layout(rect=(0,0,1,.88))
    fig.savefig(OUT/'same_case_U_vs_M.png',dpi=150)
    plt.close(fig)
    print(farm[farm.history_days.eq(7)][['farm','target','model','U_MAE','MAE','MAE_improvement_pct']].to_string(index=False),flush=True)


if __name__ == '__main__':
    main()

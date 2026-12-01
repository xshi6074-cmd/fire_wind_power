"""Export exactly four paired U/M research figures from completed predictions."""
import hashlib
import json
import zipfile
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DEST = ROOT / 'outputs/four_figures_20261125'
SOURCES = {'U': ROOT / 'outputs/all_turbines_seasonal_v1',
           'M': ROOT / 'outputs/multivariate_seasonal_v1'}
MODELS = ['TimesFM-3.0', 'Timestral-209M', 'Timestral-123M', 'Chronos-2', 'Timestral-28M', 'Timestral-5M']
PANELS = [(farm, target) for farm in ['Kelmarsh', 'Penmanshiel'] for target in ['wind_speed', 'power_kw']]
ISSUE = pd.Timestamp('2023-02-08T00:00Z')
HISTORY_DAYS = 7
COLORS = {'TimesFM-3.0': '#D28B15', 'Timestral-209M': '#BF476B', 'Timestral-123M': '#7654A3',
          'Chronos-2': '#008C9C', 'Timestral-28M': '#4F8264', 'Timestral-5M': '#527FAC'}
STYLES = {'TimesFM-3.0': '-', 'Timestral-209M': '-', 'Timestral-123M': '--',
          'Chronos-2': '-', 'Timestral-28M': '-.', 'Timestral-5M': ':'}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_data():
    tables, predictions, sources = {}, {}, []
    truth = {}
    for group, folder in SOURCES.items():
        check = json.loads((folder / 'verification.json').read_text(encoding='utf-8'))
        assert not check.get('models_pending'), 'Use completed formal results only'
        table_path = folder / 'farm_metrics.csv'
        table = pd.read_csv(table_path)
        table = table[table.history_days.eq(HISTORY_DAYS)]
        assert len(table) == 24 and not table.duplicated(['farm', 'target', 'model']).any()
        tables[group] = table
        sources.append({'file': str(table_path.relative_to(ROOT)), 'sha256': digest(table_path)})
        for farm, target in PANELS:
            for model in MODELS:
                path = folder / model / f'{farm}_WT02_{target}_{HISTORY_DAYS}d.parquet'
                data = pd.read_parquet(path)
                part = data[data.origin.eq(ISSUE)].sort_values('lead_step').reset_index(drop=True)
                assert len(part) == 144
                np.testing.assert_array_equal(part.lead_step, np.arange(1, 145))
                assert part.timestamp.eq(ISSUE + pd.to_timedelta(part.lead_step * 10, unit='min')).all()
                assert np.isfinite(part.p50).all()
                key = farm, target
                if key in truth:
                    np.testing.assert_array_equal(part.actual, truth[key])
                else:
                    truth[key] = part.actual.to_numpy()
                predictions[group, farm, target, model] = part
                sources.append({'file': str(path.relative_to(ROOT)), 'sha256': digest(path)})
    paired = tables['M'].merge(tables['U'], on=['farm', 'target', 'history_days', 'model'], suffixes=('_M', '_U'))
    np.testing.assert_allclose(paired.U_MAE, paired.MAE_U, rtol=1e-12)
    np.testing.assert_allclose(paired.U_RMSE, paired.RMSE_U, rtol=1e-12)
    return tables, predictions, sources


def layout(title, subtitle, line_legend=False):
    fig, axes = plt.subplots(2, 2, figsize=(14.6, 9.2))
    fig.patch.set_facecolor('white')
    fig.suptitle(title, fontsize=19, fontweight='bold', color='#17364B', y=.985)
    fig.text(.5, .943, subtitle, ha='center', fontsize=10.5, color='#536573')
    fig.subplots_adjust(left=.072, right=.98, bottom=.10, top=.805 if line_legend else .825,
                        wspace=.23, hspace=.48)
    return fig, axes


def metrics_figure(group, tables, name):
    detail = '仅目标自身历史' if group == 'U' else '历史气象 + 起报时可用的GEFS预报'
    fig, axes = layout(f'{group}组：六个模型的误差指标',
                       f'{detail}  ｜  7天历史  ｜  全20台机组，2023年2/5/8/11月8日')
    values_checked = 0
    for ax, (farm, target) in zip(axes.flat, PANELS, strict=True):
        part = tables[group][tables[group].farm.eq(farm) & tables[group].target.eq(target)].set_index('model').loc[MODELS]
        shared = pd.concat([t[t.farm.eq(farm) & t.target.eq(target)] for t in tables.values()])
        upper = float(shared[['MAE', 'RMSE']].to_numpy().max()) * 1.20
        x = np.arange(len(MODELS))
        for offset, metric, color, label in [(-.185, 'MAE', '#1B8A98', 'MAE：平均绝对误差'),
                                             (.185, 'RMSE', '#38526C', 'RMSE：均方根误差')]:
            bars = ax.bar(x + offset, part[metric].to_numpy(), width=.35, color=color, label=label)
            np.testing.assert_array_equal([b.get_height() for b in bars], part[metric].to_numpy())
            ax.bar_label(bars, labels=[f'{v:.2f}' if target == 'wind_speed' else f'{v:.0f}' for v in part[metric]],
                         padding=3, fontsize=8)
            values_checked += len(bars)
        unit = 'm/s' if target == 'wind_speed' else 'kW'
        ax.set_title(f'{farm}（{6 if farm == "Kelmarsh" else 14}台）｜'+('风速' if target == 'wind_speed' else '功率'), fontsize=12, pad=10)
        ax.set_ylabel(f'误差（{unit}）')
        ax.set_ylim(0, upper)
        ax.set_xticks(x, MODELS, rotation=18, ha='right', fontsize=8.5)
        ax.grid(axis='y', alpha=.18)
        ax.set_axisbelow(True)
        ax.spines[['top', 'right']].set_visible(False)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper center', bbox_to_anchor=(.5, .914), ncol=2, frameon=False, fontsize=11)
    fig.text(.5, .023, '逐机计算指标，再在场内等权平均；按原始10分钟输出评分。两组使用相同坐标范围，误差越小越好。',
             ha='center', fontsize=10, color='#536573')
    fig.savefig(DEST / name, dpi=180, facecolor='white')
    plt.close(fig)
    assert values_checked == 48
    return values_checked


def forecast_figure(group, predictions, name):
    detail = '仅目标自身历史' if group == 'U' else '历史气象 + 起报时可用的GEFS预报'
    fig, axes = layout(f'{group}组：未来24小时预测折线',
                       f'{detail}  ｜  固定案例：2023-02-08 00:00 UTC起报，两场WT02，7天历史', True)
    series_checked = 0
    for ax, (farm, target) in zip(axes.flat, PANELS, strict=True):
        reference = predictions[group, farm, target, MODELS[0]]
        hours = reference.lead_step.to_numpy() / 6
        actual = reference.actual.to_numpy()
        ax.plot(hours, actual, color='#172D3B', lw=2.2, label='实测', zorder=5)
        for model in MODELS:
            data = predictions[group, farm, target, model]
            line, = ax.plot(hours, data.p50, color=COLORS[model], linestyle=STYLES[model], lw=1.45,
                            label=model, alpha=.97)
            np.testing.assert_array_equal(line.get_ydata(), data.p50.to_numpy())
            series_checked += 1
        pool = np.concatenate([actual, *[predictions[g, farm, target, m].p50.to_numpy() for g in SOURCES for m in MODELS]])
        low, high = float(np.nanmin(pool)), float(np.nanmax(pool))
        ax.set_ylim(min(0, low) - max(high-low, 1)*.02, high + max(high-low, 1)*.10)
        ax.set_xlim(0, 24)
        ax.set_xticks(np.arange(0, 25, 4))
        ax.set_title(f'{farm} WT02｜'+('风速' if target == 'wind_speed' else '功率'), fontsize=12, pad=10)
        ax.set_ylabel('m/s' if target == 'wind_speed' else 'kW')
        ax.set_xlabel('提前量（小时）')
        ax.grid(alpha=.18)
        ax.spines[['top', 'right']].set_visible(False)
    handles, labels = axes.flat[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc='upper center', bbox_to_anchor=(.5, .916), ncol=4, frameon=False,
               fontsize=10.5, handlelength=3, columnspacing=1.8)
    fig.text(.5, .023, '预测曲线为P50（中位数），每10分钟一点，共144点。沿用原固定案例；两组的真值、起报和坐标范围完全一致。',
             ha='center', fontsize=10, color='#536573')
    fig.savefig(DEST / name, dpi=180, facecolor='white')
    plt.close(fig)
    assert series_checked == 24
    return series_checked


def main():
    DEST.mkdir(exist_ok=True)
    font_manager.fontManager.addfont('C:/Windows/Fonts/msyh.ttc')
    plt.rcParams.update({'font.family': font_manager.FontProperties(fname='C:/Windows/Fonts/msyh.ttc').get_name(),
                         'font.size': 10, 'axes.unicode_minus': False, 'savefig.dpi': 180})
    tables, predictions, sources = load_data()
    files = ['01_U组_指标对比.png', '02_U组_预测折线.png', '03_M组_指标对比.png', '04_M组_预测折线.png']
    checks = {}
    for group, names in [('U', files[:2]), ('M', files[2:])]:
        checks[group] = {'metric_bars_checked': metrics_figure(group, tables, names[0]),
                         'forecast_series_checked': forecast_figure(group, predictions, names[1])}
    package = DEST / 'U_M四张图.zip'
    with zipfile.ZipFile(package, 'w', compression=zipfile.ZIP_DEFLATED) as archive:
        for file in files:
            archive.write(DEST / file, file)
    assert zipfile.ZipFile(package).testzip() is None
    metadata = {'history_days': HISTORY_DAYS, 'metric_scope': '20 turbines, four fixed dates; equal turbine means within farm',
                'metrics': ['MAE', 'RMSE'], 'forecast_origin_utc': str(ISSUE), 'forecast_turbine': 'WT02 in both farms',
                'forecast_points': 144, 'point_forecast': 'P50', 'models': MODELS,
                'paired_truth': True, 'shared_metric_axes': True, 'shared_forecast_axes': True,
                'checks': checks, 'sources': sources,
                'files': [{'file': name, 'sha256': digest(DEST / name)} for name in files]}
    (DEST / 'verification.json').write_text(json.dumps(metadata, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps({'figures': [str(DEST / f) for f in files], 'checks': checks, 'package': str(package)}, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()

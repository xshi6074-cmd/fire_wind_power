"""Replot the registered main result from external prediction arrays.

Example: python -m wind_forecast.plot_results --curves /path/cnc_curves.npz
         --day /path/predictions_20261010.npz --output ../results
"""
import argparse
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import dates, font_manager
from .metrics import score, MS_PER_KNOT

K = 1 / MS_PER_KNOT
PCT = lambda v: 'NA' if v is None else f'{100*v:.1f}%'


def set_font(font):
    if font:
        font_manager.fontManager.addfont(font)
        plt.rcParams['font.family'] = [font_manager.FontProperties(fname=font).get_name(), 'DejaVu Sans']
    plt.rcParams['axes.unicode_minus'] = False


def table_row(label, pred, truth, mask):
    s = score(pred, truth, mask)
    return [label, f"{s['mse']:.3f}", f"{s['rmse']:.3f}", PCT(s['recall']), PCT(s['accuracy']), PCT(s['precision'])]


def seasonal(curves, output):
    z = np.load(curves, allow_pickle=False)
    y, m = z['truth'], z['mask']
    days = np.arange(np.datetime64('2023-01-01'), np.datetime64('2024-01-01'))
    if y.shape != (365, 72) or m.shape != y.shape:
        raise ValueError('expected CNC 2023 arrays with shape (365,72)')
    fig, axes = plt.subplots(4, 2, figsize=(25, 14), gridspec_kw={'width_ratios': [3.3, 2.4]})
    for index, (month, name) in enumerate([(1, '冬季'), (4, '春季'), (7, '夏季'), (10, '秋季')]):
        begin = np.datetime64(f'2023-{month:02d}-15')
        select = (days >= begin) & (days < begin + 14)
        times = (days[select, None] + (np.arange(72)[None] * 20 + 15).astype('timedelta64[m]')).ravel()
        actual, valid = y[select], m[select]
        ax, ta = axes[index]
        ax.plot(times, np.where(valid, actual * K, np.nan).ravel(), color='black', lw=.7, label='有效观测')
        bad = (~valid).ravel()
        starts = np.flatnonzero(bad & ~np.r_[False, bad[:-1]])
        ends = np.flatnonzero(bad & ~np.r_[bad[1:], False]) + 1
        for a, b in zip(starts, ends):
            if b - a >= 3:
                ax.axvspan(times[a] - np.timedelta64(10, 'm'), times[b-1] + np.timedelta64(10, 'm'), color='#bac3ce', alpha=.3, lw=0)
        cells = []
        for label, key, color, line in [('原完整模型', 'RA', '#147c9c', '-'), ('NAM中心预报', 'nam', '#d58a27', '--')]:
            p = z[key][select]
            ax.plot(times, (p*K).ravel(), color=color, ls=line, lw=1, label=label)
            cells.append(table_row(label, p, actual, valid))
        ax.axhline(8*K, color='#89939d', ls='--', lw=.8)
        ax.set_title(f'{name} 2023-{month:02d}-15—28 UTC；有效N={valid.sum()}，真强风={(valid & (actual >= 8)).sum()}', loc='left')
        ax.set_ylabel('风速（节）'); ax.xaxis.set_major_formatter(dates.DateFormatter('%m-%d')); ax.grid(alpha=.15)
        if not index: ax.legend(fontsize=8)
        ta.axis('off')
        t = ta.table(cellText=cells, colLabels=['方案', 'MSE节²', 'RMSE节', '召回率', '准确率', '精确率'], cellLoc='center', bbox=[0, .1, 1, .8])
        t.auto_set_font_size(False); t.set_fontsize(9)
    fig.suptitle('原模型与NAM：三seed连续预测平均；2023完整探索验证', fontsize=14)
    fig.tight_layout(rect=[0, 0, 1, .95]); fig.savefig(output, dpi=140); plt.close(fig)


def single_day(path, output):
    z = np.load(path, allow_pickle=False)
    y, m = z['truth_ms'], z['mask']
    times = z['time_utc_seconds'].astype('datetime64[s]')
    pred = z['RA_raw_seed_ms'].astype(float).mean(0)
    fig, axes = plt.subplots(2, 1, figsize=(14, 8), gridspec_kw={'height_ratios': [4, 1]})
    ax, ta = axes; ta.axis('off')
    ax.plot(times, np.where(m, y*K, np.nan), color='black', label='有效观测')
    cells = []
    for label, p, color, line in [('原完整模型', pred, '#147c9c', '-'), ('NAM中心预报', z['nam_ms'], '#d58a27', '--')]:
        ax.plot(times, p*K, color=color, ls=line, label=label)
        cells.append(table_row(label, p, y, m))
    ax.axhline(8*K, color='gray', ls='--'); ax.set_ylabel('风速（节）')
    ax.set_title(f'2026-10-10 CNC · UTC · 有效N={m.sum()}，真强风={(m & (y >= 8)).sum()}')
    ax.xaxis.set_major_formatter(dates.DateFormatter('%H:%M')); ax.grid(alpha=.2); ax.legend()
    t = ta.table(cellText=cells, colLabels=['方案', 'MSE节²', 'RMSE节', '召回率', '准确率', '精确率'], cellLoc='center', bbox=[0,.1,1,.8]); t.auto_set_font_size(False); t.set_fontsize(10)
    fig.tight_layout(); fig.savefig(output, dpi=160); plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--curves', required=True, type=Path)
    parser.add_argument('--day', required=True, type=Path)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--font', help='path to a font with Chinese glyphs')
    args = parser.parse_args(); args.output.mkdir(parents=True, exist_ok=True); set_font(args.font)
    seasonal(args.curves, args.output/'seasons_main_result.png')
    single_day(args.day, args.output/'day_20261010.png')


if __name__ == '__main__':
    main()

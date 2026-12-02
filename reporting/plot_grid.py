"""Plot NEW paired wind/power score tables. No model execution or re-scoring."""
import argparse
import csv
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path

FIELDS = {'target', 'farm', 'D', 'H', 'method', 'seed', 'status', 'value',
          'n', 'comparison_id', 'record'}


def load(config_path, scores_path):
    config = json.loads(Path(config_path).read_text(encoding='utf-8'))
    for field in ('title', 'protocol', 'farms', 'D', 'H', 'methods', 'baseline'):
        if not config.get(field):
            raise ValueError(f'missing config field: {field}')
    methods = {m['id']: m for m in config['methods']}
    if len(methods) != len(config['methods']) or config['baseline'] not in methods:
        raise ValueError('method ids must be unique and include baseline')
    for method in methods.values():
        if not method.get('label') or not method.get('color'):
            raise ValueError('each method needs a readable label and fixed color')
    if any(not isinstance(d, int) or d <= 0 for d in config['D']):
        raise ValueError('D must contain positive integer days')
    if any(not isinstance(h, int) or h <= 0 for h in config['H']):
        raise ValueError('H must contain positive integer 10-minute steps')
    for key in ('D', 'H', 'farms'):
        if len(set(config[key])) != len(config[key]):
            raise ValueError(f'duplicate {key}')
    cells = defaultdict(list)
    seen = set()
    with Path(scores_path).open(encoding='utf-8-sig', newline='') as stream:
        reader = csv.DictReader(stream)
        if not FIELDS.issubset(reader.fieldnames or []):
            raise ValueError(f'required columns: {sorted(FIELDS)}')
        for row in reader:
            row['D'], row['H'] = int(row['D']), int(row['H'])
            key = (row['target'], row['farm'], row['D'], row['H'], row['method'])
            if (row['target'] not in {'wind', 'power'} or row['farm'] not in config['farms']
                    or row['D'] not in config['D'] or row['H'] not in config['H']
                    or row['method'] not in methods):
                raise ValueError(f'row outside declared figure scope: {key}')
            if key + (row['seed'],) in seen:
                raise ValueError(f'duplicate method/cell/seed: {key}')
            seen.add(key + (row['seed'],))
            if row['status'] not in {'scored', 'missing', 'failed', 'pending_audit'}:
                raise ValueError(f'unknown status: {row["status"]}')
            if row['status'] == 'scored':
                row['value'], row['n'] = float(row['value']), int(row['n'])
                if (not math.isfinite(row['value']) or row['value'] < 0 or row['n'] <= 0
                        or not row['comparison_id'] or not row['record'] or not row['seed']):
                    raise ValueError(f'invalid score/count/provenance: {key}')
            elif row['value'].strip():
                raise ValueError('unscored rows must leave value empty; never use zero')
            cells[key].append(row)
    # Require explicit coverage, including missing/failed rows for incomplete work.
    for target in ('wind', 'power'):
        for farm in config['farms']:
            for d in config['D']:
                for h in config['H']:
                    available = {}
                    for method in methods:
                        key = (target, farm, d, h, method)
                        if key not in cells:
                            raise ValueError(f'undeclared missing cell: {key}; add a status row')
                        rows = cells[key]
                        scored = [r for r in rows if r['status'] == 'scored']
                        if scored and len(scored) != len(rows):
                            raise ValueError(f'partial seed completion: {key}; finish or mark pending_audit')
                        if scored:
                            available[method] = scored
                    if available:
                        baseline = available.get(config['baseline'])
                        if not baseline:
                            raise ValueError(f'scored variant without scored baseline: {target,farm,d,h}')
                        expected = {r['seed']: (r['comparison_id'], r['n']) for r in baseline}
                        for method, rows in available.items():
                            actual = {r['seed']: (r['comparison_id'], r['n']) for r in rows}
                            if actual != expected:
                                raise ValueError(f'unpaired seed/samples/protocol: {target,farm,d,h,method}')
    return config, cells


def render(config, cells, output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    import numpy as np
    plt.rcParams['font.family'] = ['Microsoft YaHei', 'DejaVu Sans']
    plt.rcParams['axes.unicode_minus'] = False
    summary = []
    ds = sorted(config['D'])
    for target, unit, label in [('wind', 'm/s', '风速'), ('power', 'kW', '整场功率')]:
        for h in config['H']:
            fig, axes = plt.subplots(2, len(config['farms']), squeeze=False,
                                     figsize=(6 * len(config['farms']), 7))
            for col, farm in enumerate(config['farms']):
                for method in config['methods']:
                    means, spreads, deltas = [], [], []
                    for d in ds:
                        rows = cells[(target, farm, d, h, method['id'])]
                        good = [r for r in rows if r['status'] == 'scored']
                        values = [r['value'] for r in good]
                        mean = float(np.mean(values)) if values else math.nan
                        std = float(np.std(values, ddof=1)) if len(values) > 1 else 0.0
                        base = {r['seed']: r['value'] for r in cells[(target, farm, d, h, config['baseline'])]
                                if r['status'] == 'scored'}
                        delta = float(np.mean([r['value'] - base[r['seed']] for r in good])) if good else math.nan
                        means.append(mean); spreads.append(std); deltas.append(delta)
                        summary.append(dict(target=target, farm=farm, D=d, H=h, method=method['id'],
                                            status='scored' if good else rows[0]['status'],
                                            seed_count=len(values), mean=mean, sample_std=std,
                                            paired_delta=delta))
                    style = '--' if method['id'] == config['baseline'] else '-'
                    axes[0, col].plot(ds, means, marker='o', ls=style, color=method['color'], label=method['label'])
                    axes[0, col].fill_between(ds, np.array(means)-spreads, np.array(means)+spreads,
                                               color=method['color'], alpha=.12)
                    axes[1, col].plot(ds, deltas, marker='o', ls=style, color=method['color'])
                axes[0, col].set_title(f'{farm} · 未来{h / 6:g}h')
                axes[0, col].set_ylabel(f'{label} RMSE ({unit})')
                axes[1, col].set_ylabel(f'相对基线 ΔRMSE ({unit})')
                axes[1, col].axhline(0, color='grey', lw=.8)
                axes[1, col].set_xlabel('冷启动数据量 D（天）')
                for ax in axes[:, col]:
                    ax.set_xscale('log'); ax.set_xticks(ds); ax.set_xticklabels(ds); ax.grid(alpha=.25)
            handles, labels = axes[0, 0].get_legend_handles_labels()
            fig.legend(handles, labels, loc='lower center', ncol=min(3, len(labels)), fontsize=9)
            fig.suptitle(f'{config["title"]} · {label}\n{config["protocol"]}；seed均值±样本标准差，缺格断线')
            fig.tight_layout(rect=(0, .09 + .025 * (len(labels)//3), 1, .91))
            fig.savefig(output / f'fig_{target}_rmse_H{h}.png', dpi=150)
            plt.close(fig)
    with (output/'plot_summary.csv').open('w', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(summary[0]))
        writer.writeheader(); writer.writerows(summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True, type=Path)
    parser.add_argument('--scores', required=True, type=Path)
    parser.add_argument('--output-dir', required=True, type=Path)
    parser.add_argument('--check-only', action='store_true')
    args = parser.parse_args()
    config, cells = load(args.config, args.scores)
    if args.check_only:
        print(f'coverage/pair metadata checked: {len(cells)} cells; not scientific verification')
        return
    if not any(r['status'] == 'scored' for rows in cells.values() for r in rows):
        parser.error('no scored rows: blank templates cannot be published as result figures')
    out = args.output_dir.resolve()
    root = Path(__file__).resolve().parents[1]
    if out.is_relative_to(root) or (out.exists() and any(out.iterdir())):
        parser.error('choose a new empty output directory outside the repository')
    out.mkdir(parents=True, exist_ok=True)
    render(config, cells, out)
    hashes = lambda paths: {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}
    (out/'manifest.json').write_text(json.dumps({
        'inputs': hashes([args.config, args.scores, Path(__file__)]),
        'outputs': hashes(list(out.glob('*.png')) + [out/'plot_summary.csv']),
        'visual_review': 'pending', 'scope': 'score-table visualization; no pointwise scoring'}, indent=2), encoding='utf-8')
    print(f'{len(config["H"]) * 2} figures written to {out}')


if __name__ == '__main__':
    main()

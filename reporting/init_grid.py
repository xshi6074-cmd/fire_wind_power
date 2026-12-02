"""Create a blank delivery table for a new method; contains no experiment scores."""
import argparse
import csv
import json
from pathlib import Path
from plot_grid import FIELDS


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--output-dir', required=True, type=Path)
    ap.add_argument('--method', required=True, help='stable new method id')
    ap.add_argument('--label', required=True, help='readable Chinese method name')
    args = ap.parse_args()
    if args.method == 'baseline':
        ap.error('new method id must differ from baseline')
    out = args.output_dir
    if out.exists() and any(out.iterdir()):
        ap.error('use an empty directory')
    out.mkdir(parents=True, exist_ok=True)
    config = dict(title='填写模块与唯一改动', protocol='填写已审定的评分口径/版本',
                  farms=['Kelmarsh', 'Penmanshiel'], D=[7, 14, 30, 90], H=[6, 24, 144],
                  baseline='baseline', methods=[dict(id='baseline', label='填写已有基线名称', color='#1f77b4'),
                                               dict(id=args.method, label=args.label, color='#ff7f0e')])
    (out/'figure.json').write_text(json.dumps(config, ensure_ascii=False, indent=2), encoding='utf-8')
    with (out/'scores.csv').open('w', encoding='utf-8', newline='') as stream:
        fields = ['target','farm','D','H','method','seed','status','value','n','comparison_id','record']
        assert set(fields) == FIELDS
        writer = csv.DictWriter(stream, fieldnames=fields); writer.writeheader()
        for target in ('wind','power'):
            for farm in config['farms']:
                for d in config['D']:
                    for h in config['H']:
                        for method in config['methods']:
                            writer.writerow(dict(target=target, farm=farm, D=d, H=h,
                                                 method=method['id'], status='missing'))
    print(f'Blank config/table created in {out}; replace labels and fill from actual scoring records')


if __name__ == '__main__':
    main()

"""Score paired forecasts and independently check labels and metric arithmetic."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error

ROOT = Path(__file__).resolve().parents[1]
COMMON = [0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9]
FULL = [0.05,*COMMON,0.95]

def qc(q):
    return f'p{round(q*100):02d}'

def point_score(group, column='p50'):
    valid = np.isfinite(group.actual)
    y = group.loc[valid,'actual'].to_numpy()
    pred = group.loc[valid,column].to_numpy()
    assert np.isfinite(pred).all(), 'Failed forecasts must not silently disappear from scoring'
    if not len(y):
        return {'points':0,'MAE':np.nan,'RMSE':np.nan}
    mae = float(np.abs(y-pred).mean())
    rmse = float(np.sqrt(np.square(y-pred).mean()))
    assert np.isclose(mae,mean_absolute_error(y,pred),atol=1e-10)
    assert np.isclose(rmse,np.sqrt(mean_squared_error(y,pred)),atol=1e-10)
    return {'points':len(y),'MAE':mae,'RMSE':rmse}

def wql(group, levels):
    if not all(qc(q) in group for q in levels):
        return np.nan
    data = group[np.isfinite(group.actual)]
    y = data.actual.to_numpy()[:,None]
    pred = data[[qc(q) for q in levels]].to_numpy()
    denom = float(np.abs(y).sum())
    if not denom:
        return np.nan
    residual = y-pred
    loss = np.maximum(np.asarray(levels)*residual,(np.asarray(levels)-1)*residual)
    return float(2*loss.sum()/(len(levels)*denom))

def score_directory(cohort):
    out = ROOT/f'outputs/comparison_{cohort}_v1'
    protocol = json.loads((out/'protocol.json').read_text(encoding='utf-8'))
    metrics, leads, aggregates, metadata = [], [], [], []
    reference = {}
    for name in protocol['models']:
        runtime = out/name/'runtime.json'
        if not runtime.exists():
            continue
        meta = json.loads(runtime.read_text(encoding='utf-8'))
        assert meta['weights_unchanged']
        assert meta['parameter_sha256_before'] == meta['parameter_sha256_after']
        metadata.append(meta)
        files = sorted((out/name).glob('*.parquet'))
        assert len(files)==16 and len(meta['groups'])==16, 'Incomplete model run'
        for file in files:
            data = pd.read_parquet(file)
            farm, target, days = data.iloc[0][['farm','target','history_days']]
            assert data.groupby('origin').size().eq(144).all()
            assert not data.duplicated(['origin','timestamp']).any()
            assert data.timestamp.eq(data.origin+pd.to_timedelta(data.lead_step*10,unit='min')).all()
            clean = pd.read_parquet(ROOT/f'data/clean/{farm}/WT01_2023.parquet')
            np.testing.assert_allclose(data.actual,clean[target].reindex(data.timestamp),equal_nan=True)
            key = (farm,target)
            paired = data[['origin','timestamp','actual']].reset_index(drop=True)
            if key in reference:
                pd.testing.assert_frame_equal(paired,reference[key])
            else:
                reference[key] = paired
            ids = {'farm':farm,'turbine':1,'target':target,'history_days':int(days),'model':name}
            stats = {**ids,'parameters':meta['parameters'],**point_score(data),
                     'origins':int(data.origin.nunique()),'WQL9':wql(data,COMMON),'WQL11':wql(data,FULL)}
            stats['nRMSE_pct'] = stats['RMSE']/2050*100 if target=='power_kw' else np.nan
            quantile_columns=[qc(q) for q in meta['levels']]
            stats['quantile_crossing_pct']=float((np.diff(data[quantile_columns].to_numpy(),axis=-1)<-1e-4).any(axis=-1).mean()*100)
            valid = data[np.isfinite(data.actual)]
            for coverage,lower,upper in [(80,'p10','p90'),(90,'p05','p95')]:
                if lower in data and upper in data:
                    stats[f'coverage{coverage}_pct'] = float(valid.actual.between(valid[lower],valid[upper]).mean()*100)
                    stats[f'width{coverage}'] = float((valid[upper]-valid[lower]).mean())
                else:
                    stats[f'coverage{coverage}_pct'] = np.nan
                    stats[f'width{coverage}'] = np.nan
            metrics.append(stats)
            for low,high in [(0,1),(1,6),(6,12),(12,24)]:
                part = data[data.lead_step.gt(low*6)&data.lead_step.le(high*6)]
                leads.append({**ids,'type':'band','lead':f'({low},{high}]h',**point_score(part)})
            for step in [1,3,6,18,36,72,144]:
                leads.append({**ids,'type':'exact','lead':f'{step*10}min',**point_score(data[data.lead_step.eq(step)])})
            for minutes in [30,60]:
                block = data.assign(bin=(data.lead_step-1)//(minutes//10)).groupby(['origin','bin']).agg(
                    actual=('actual','mean'), p50=('p50','mean'), count=('actual','count'))
                block = block[block['count'].eq(minutes//10)]
                aggregates.append({**ids,'interval_minutes':minutes,**point_score(block),
                                   'interval_forecasts':'N/A: only marginal quantiles; no joint paths'})
    if not metrics:
        raise ValueError('No finished models')
    frame = pd.DataFrame(metrics)
    frame.to_csv(out/'metrics.csv',index=False,encoding='utf-8-sig')
    frame.to_json(out/'metrics.json',orient='records',force_ascii=False,indent=2)
    pd.DataFrame(leads).to_csv(out/'lead_metrics.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(aggregates).to_csv(out/'aggregated_metrics.csv',index=False,encoding='utf-8-sig')
    order = [m['name'] for m in sorted(metadata,key=lambda m:m['parameters'],reverse=True)]
    summary = frame.pivot(index=['farm','target','model','parameters'],columns='history_days',values='MAE').reset_index()
    summary = summary.rename(columns={1:'MAE_1day',2:'MAE_2day',3:'MAE_3day',7:'MAE_7day'})
    summary.to_csv(out/'MAE_summary.csv',index=False,encoding='utf-8-sig')
    font = Path('C:/Windows/Fonts/msyh.ttc')
    if font.exists():
        font_manager.fontManager.addfont(str(font))
        plt.rcParams['font.family'] = font_manager.FontProperties(fname=str(font)).get_name()
    plt.rcParams.update({'font.size':10,'axes.unicode_minus':False,'axes.spines.top':False,'axes.spines.right':False})
    fig,axes = plt.subplots(2,2,figsize=(12,8))
    for row,farm in enumerate(['Kelmarsh','Penmanshiel']):
        for col,target in enumerate(['wind_speed','power_kw']):
            ax = axes[row,col]
            values = frame[(frame.farm==farm)&(frame.target==target)].pivot(index='model',columns='history_days',values='MAE').reindex(order)
            ax.imshow(values.to_numpy(),cmap='Blues',aspect='auto',alpha=.6)
            ax.set_xticks(range(4),['1天','2天','3天','7天'])
            ax.set_yticks(range(len(order)),order)
            ax.set_title(f'{farm} 风速 MAE（m/s）' if target=='wind_speed' else f'{farm} 功率 MAE（kW）',pad=12)
            for y in range(len(order)):
                for x in range(4):
                    value = values.iloc[y,x]
                    ax.text(x,y,f'{value:.2f}' if target=='wind_speed' else f'{value:.1f}',ha='center',va='center',color='#132D46')
            ax.set_xlabel('输入历史长度')
    fig.suptitle('冻结模型对照：数值越小越好\n'+('原试跑日期：2023年4月8—9日' if cohort=='pilot' else '预先固定四季日期：2023年2/5/8/11月8日'),fontsize=14)
    fig.tight_layout(rect=(0,0,1,.91))
    fig.savefig(out/'model_comparison.png',dpi=150)
    plt.close(fig)
    verification = {'models_complete':order,'models_pending':[x for x in protocol['models'] if x not in order],
                    'metric_rows':len(frame),'forecasts':int(frame.origins.sum()),
                    'prediction_rows':int(frame.origins.sum())*144,'scored_points':int(frame.points.sum()),
                    'labels_rechecked':True,'origins_and_labels_paired':True,'all_outputs_144_steps':True,
                    'all_point_scores_crosschecked_sklearn':True,'all_weights_unchanged':True,
                    'probabilistic_aggregation':'N/A; no fabricated interval from averaged marginal quantiles'}
    if cohort=='pilot' and (out/'Chronos-2/runtime.json').exists():
        deltas=[]
        for file in sorted((out/'Chronos-2').glob('*.parquet')):
            previous=pd.read_parquet(ROOT/'outputs/pilot_20230408_09'/file.name)
            current=pd.read_parquet(file)
            delta=float(np.abs(previous.chronos_p50.to_numpy()-current.p50.to_numpy()).max())
            np.testing.assert_allclose(previous.chronos_p50,current.p50,rtol=2e-4,atol=.01)
            deltas.append(delta)
        verification['previous_chronos_p50_max_abs_difference']=max(deltas)
    (out/'verification.json').write_text(json.dumps(verification,indent=2),encoding='utf-8')
    print(json.dumps({'cohort':cohort,**verification},ensure_ascii=False),flush=True)
    return frame,metadata,verification

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--cohort',choices=['pilot','seasonal'],default='pilot')
    args=parser.parse_args()
    score_directory(args.cohort)

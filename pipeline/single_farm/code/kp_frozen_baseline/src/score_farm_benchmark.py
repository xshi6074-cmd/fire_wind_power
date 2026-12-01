"""Score every turbine, then average turbine metrics equally within each farm."""
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
import numpy as np
import pandas as pd

from run_farm_benchmark import OUT, ROOT, sha256
from score_comparison import point_score, wql, COMMON, FULL, qc

def main():
    manifest=json.loads((OUT/'input_manifest.json').read_text())
    protocol=json.loads((OUT/'protocol.json').read_text())
    assert manifest['origin_storage_unit']=='ns'
    assert manifest['protocol_sha256']==sha256(OUT/'protocol.json')
    references,clean_cache={},{}
    rows,leads,aggregates,runtimes=[],[],[],[]
    for model in protocol['models']:
        path=OUT/model/'runtime.json'
        if not path.exists():
            continue
        runtime=json.loads(path.read_text())
        assert runtime['weights_unchanged']
        assert runtime['parameter_sha256_before']==runtime['parameter_sha256_after']
        assert runtime['input_manifest_sha256']==sha256(OUT/'input_manifest.json')
        assert len(runtime['groups'])==len(manifest['groups'])==160
        runtimes.append(runtime)
        for group in manifest['groups']:
            file=OUT/model/f"{group['key']}.parquet"
            receipt=json.loads(file.with_suffix('.json').read_text())
            assert receipt['output_sha256']==sha256(file)
            data=pd.read_parquet(file)
            for col in ['origin','timestamp']:
                data[col]=pd.to_datetime(data[col],utc=True).dt.as_unit('ns')
            assert data.groupby('origin').size().eq(144).all()
            assert data.origin.nunique()==group['origins']
            assert not data.duplicated(['origin','timestamp']).any()
            assert data.timestamp.eq(data.origin+pd.to_timedelta(data.lead_step*10,unit='min')).all()
            assert data.timestamp.min().year==2023, 'Timestamp storage unit mismatch'
            key=(group['farm'],group['turbine'])
            if key not in clean_cache:
                clean_cache[key]=pd.read_parquet(ROOT/f'data/clean/{key[0]}/WT{key[1]:02d}_2023.parquet')
                clean_cache[key].index=clean_cache[key].index.as_unit('ns')
            np.testing.assert_array_equal(data.actual.to_numpy(),clean_cache[key][group['target']].reindex(data.timestamp).to_numpy())
            paired=data[['origin','timestamp','actual']].reset_index(drop=True)
            pair_key=(*key,group['target'])
            if pair_key not in references:
                references[pair_key]=paired
            else:
                pd.testing.assert_frame_equal(paired,references[pair_key])
            qcols=[qc(q) for q in runtime['levels']]
            assert np.isfinite(data[qcols].to_numpy()).all()
            ids={k:group[k] for k in ['farm','turbine','target','history_days']}
            ids['model']=model
            metric={**ids,'parameters':runtime['parameters'],**point_score(data),
                    'origins':group['origins'],'planned_origins':96,
                    'windows_with_missing':group['windows_with_missing'],
                    'WQL9':wql(data,COMMON),'WQL11':wql(data,FULL)}
            metric['nRMSE_pct']=metric['RMSE']/2050*100 if group['target']=='power_kw' else np.nan
            metric['quantile_crossing_pct']=float((np.diff(data[qcols].to_numpy(),axis=-1)<-1e-4).any(axis=-1).mean()*100)
            valid=data[np.isfinite(data.actual)]
            for coverage,low,high in [(80,'p10','p90'),(90,'p05','p95')]:
                metric[f'coverage{coverage}_pct']=float(valid.actual.between(valid[low],valid[high]).mean()*100) if low in data else np.nan
                metric[f'width{coverage}']=float((valid[high]-valid[low]).mean()) if low in data else np.nan
            rows.append(metric)
            for low,high in [(0,1),(1,6),(6,12),(12,24)]:
                part=data[data.lead_step.gt(low*6)&data.lead_step.le(high*6)]
                leads.append({**ids,'type':'band','lead':f'({low},{high}]h',**point_score(part)})
            for step in [1,3,6,18,36,72,144]:
                leads.append({**ids,'type':'exact','lead':f'{step*10}min',**point_score(data[data.lead_step.eq(step)])})
            for minutes in [30,60]:
                block=data.assign(bin=(data.lead_step-1)//(minutes//10)).groupby(['origin','bin']).agg(
                    actual=('actual','mean'),p50=('p50','mean'),count=('actual','count'))
                aggregates.append({**ids,'interval_minutes':minutes,**point_score(block[block['count'].eq(minutes//10)])})
        print(f'Validated and scored {model}: 160 groups',flush=True)
    if not rows:
        raise ValueError('No completed models')
    turbines=pd.DataFrame(rows)
    turbines.to_csv(OUT/'turbine_metrics.csv',index=False,encoding='utf-8-sig')
    ids=['farm','target','history_days','model']
    mean_columns=['MAE','RMSE','nRMSE_pct','WQL9','WQL11','coverage80_pct','width80','coverage90_pct','width90','quantile_crossing_pct']
    farms=turbines.groupby(ids)[mean_columns].mean()
    counts=turbines.groupby(ids).agg(turbines=('turbine','nunique'),scorable_turbines=('MAE','count'),
                points=('points','sum'),origins=('origins','sum'),planned_origins=('planned_origins','sum'),parameters=('parameters','first'))
    farms=farms.join(counts).reset_index()
    farms['aggregation']='arithmetic mean of per-turbine metrics, including RMSE; not pooled samples'
    farms.to_csv(OUT/'farm_metrics.csv',index=False,encoding='utf-8-sig')
    farms.to_json(OUT/'farm_metrics.json',orient='records',force_ascii=False,indent=2,double_precision=15)
    for name,items,extra in [('lead_metrics',leads,['type','lead']),('aggregated_metrics',aggregates,['interval_minutes'])]:
        detail=pd.DataFrame(items)
        detail.to_csv(OUT/f'turbine_{name}.csv',index=False,encoding='utf-8-sig')
        grouped=detail.groupby(ids+extra)[['MAE','RMSE']].mean().reset_index()
        grouped.to_csv(OUT/f'farm_{name}.csv',index=False,encoding='utf-8-sig')
    order=[r['name'] for r in sorted(runtimes,key=lambda r:r['parameters'],reverse=True)]
    font=Path('C:/Windows/Fonts/msyh.ttc')
    font_manager.fontManager.addfont(str(font))
    plt.rcParams.update({'font.family':font_manager.FontProperties(fname=str(font)).get_name(),'font.size':10,'axes.unicode_minus':False})
    fig,axes=plt.subplots(2,2,figsize=(12,8))
    for row,farm in enumerate(['Kelmarsh','Penmanshiel']):
        for col,target in enumerate(['wind_speed','power_kw']):
            ax=axes[row,col]
            table=farms[(farms.farm==farm)&(farms.target==target)].pivot(index='model',columns='history_days',values='MAE').reindex(order)
            ax.imshow(table.to_numpy(),cmap='Blues',aspect='auto',alpha=.6)
            ax.set_xticks(range(4),['1天','2天','3天','7天'])
            ax.set_yticks(range(len(order)),order)
            n=len(protocol['turbines'][farm])
            ax.set_title(f'{farm} {n}台｜'+('风速 MAE（m/s）' if target=='wind_speed' else '功率 MAE（kW）'),pad=12)
            for y in range(len(order)):
                for x in range(4):
                    ax.text(x,y,f'{table.iloc[y,x]:.2f}' if target=='wind_speed' else f'{table.iloc[y,x]:.1f}',ha='center',va='center',color='#132D46')
            ax.set_xlabel('输入历史长度')
    fig.suptitle('全部20台机组｜2023年2/5/8/11月8日\n先逐机评分，再按机组等权平均；数值越小越好',fontsize=14)
    fig.tight_layout(rect=(0,0,1,.91))
    fig.savefig(OUT/'farm_comparison.png',dpi=150)
    plt.close(fig)
    # Fixed example, selected independently of model errors: first seasonal
    # origin, WT02, seven-day history, one representative per model family.
    example_models=[('TimesFM-3.0','#CF8D19'),('Chronos-2','#008A98'),('Timestral-209M','#B34968')]
    if all(name in order for name,_ in example_models):
        fig,axes=plt.subplots(2,2,figsize=(12,7.5))
        issued=pd.Timestamp('2023-02-08',tz='UTC')
        for row,farm in enumerate(['Kelmarsh','Penmanshiel']):
            for col,target in enumerate(['wind_speed','power_kw']):
                ax=axes[row,col]
                for index,(name,color) in enumerate(example_models):
                    d=pd.read_parquet(OUT/name/f'{farm}_WT02_{target}_7d.parquet')
                    part=d[d.origin.eq(issued)].sort_values('lead_step')
                    x=part.lead_step.to_numpy()/6
                    if index==0:
                        ax.plot(x,part.actual,color='#172D3B',lw=1.7,label='实测')
                    ax.plot(x,part.p50,color=color,lw=1.3,label=name)
                ax.set_title(f'{farm} WT02｜'+('风速' if target=='wind_speed' else '功率'))
                ax.set_xlabel('提前量（小时）')
                ax.set_ylabel('m/s' if target=='wind_speed' else 'kW')
                ax.grid(alpha=.18)
        handles,labels=axes[0,0].get_legend_handles_labels()
        fig.legend(handles,labels,loc='upper center',bbox_to_anchor=(.5,.94),ncol=4,frameon=False)
        fig.suptitle('固定示例：2023年2月8日00:00 UTC起报｜7天历史｜三个模型家族',fontsize=13)
        fig.tight_layout(rect=(0,0,1,.88))
        fig.savefig(OUT/'forecast_example.png',dpi=150)
        plt.close(fig)
    previous=pd.read_csv(ROOT/'outputs/comparison_seasonal_v1/metrics.csv')
    sensitivity=farms.merge(previous[ids+['MAE','RMSE']],on=ids,suffixes=('_all_turbines','_WT01'))
    sensitivity.to_csv(OUT/'WT01_vs_all_turbines.csv',index=False,encoding='utf-8-sig')
    verification={'models_complete':order,'models_pending':[m for m in protocol['models'] if m not in order],
                  'turbines':20,'metric_rows_per_turbine':len(turbines),'metric_rows_farm':len(farms),
                  'forecasts':int(turbines.origins.sum()),'prediction_rows':int(turbines.origins.sum())*144,
                  'scored_points':int(turbines.points.sum()),'common_input_exclusions_per_model':len(manifest['eligibility_failures']),
                  'source_labels_rechecked':True,'origins_and_labels_paired':True,'all_outputs_144_steps':True,
                  'all_point_scores_crosschecked_sklearn':True,'all_weights_unchanged':True,
                  'farm_aggregation':'equal weight of per-turbine metric values; farms kept separate',
                  'timestamp_storage_unit':'ns explicitly; original timestamp semantics still unconfirmed'}
    (OUT/'verification.json').write_text(json.dumps(verification,indent=2),encoding='utf-8')
    print(json.dumps(verification,ensure_ascii=False),flush=True)

if __name__=='__main__':
    main()

"""Paired evaluation of direct M+physical-reference power forecasts."""
import json
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from prepare_multivariate import ROOT, OUT as M, sha, write_json
from score_comparison import point_score, wql, COMMON, FULL

DEST = ROOT/'outputs/physical_reference_seasonal_v1'
ORDER = ['TimesFM-3.0', 'Timestral-209M', 'Timestral-123M', 'Chronos-2', 'Timestral-28M', 'Timestral-5M']
IDS = ['farm', 'target', 'history_days', 'model']


def checked_inputs(manifest):
    source = json.loads((M/'input_manifest.json').read_text(encoding='utf-8'))
    originals = {g['key']: g for g in source['groups']}
    cache = {}
    for g in manifest['groups']:
        old = originals[g['key']]
        assert g['M_input_sha256'] == old['input_sha256']
        newfile, oldfile = DEST/g['input_path'], M/old['input_path']
        assert sha(newfile) == g['input_sha256'] and sha(oldfile) == old['input_sha256']
        with np.load(newfile) as a, np.load(oldfile) as b:
            for k in ['histories', 'past', 'actual', 'origins', 'past_names', 'history_weather_inits', 'future_weather_inits']:
                np.testing.assert_array_equal(a[k], b[k])
            np.testing.assert_array_equal(a['known'][:, :11], b['known'])
            np.testing.assert_array_equal(a['known_names'][:11], b['known_names'])
            assert a['known_names'][-1] == 'physical_reference_power_kw'
            assert a['known'].shape[1] == 12 and a['known'].shape[-1] == g['history_days']*144+144
            assert (a['future_weather_inits']+6*3600*10**9 <= a['origins'][:, None]).all()
            pref = a['known'][:, -1, -144:].copy()
            assert np.isfinite(pref).all() and ((pref >= 0) & (pref <= g['physical_static']['rated_power_kw'])).all()
            cache[g['key']] = {'actual': a['actual'].copy(), 'origins': a['origins'].copy(), 'reference': pref}
    assert len(cache) == 80
    # Reference alone has no dependence on the selected historical window.
    for g in manifest['groups']:
        other = next(x for x in manifest['groups'] if x['farm'] == g['farm'] and x['turbine'] == g['turbine'] and x['history_days'] == 7)
        np.testing.assert_array_equal(cache[g['key']]['reference'], cache[other['key']]['reference'])
    return cache


def main():
    protocol = json.loads((DEST/'protocol.json').read_text(encoding='utf-8'))
    manifest = json.loads((DEST/'input_manifest.json').read_text(encoding='utf-8'))
    assert protocol['complete_M_plus_S'] is False
    assert protocol['physics']['residual_prediction'] is False
    assert protocol['physics']['final_output_adds_reference'] is False
    assert manifest['source_M_manifest_sha256'] == sha(M/'input_manifest.json')
    assert manifest['static_source_sha256'] == sha(M/'static_parameters.csv')
    if '--plots-only' in sys.argv:
        check = json.loads((DEST/'verification.json').read_text(encoding='utf-8'))
        assert not check['models_pending']
        plot_results(pd.read_csv(DEST/'farm_metrics.csv'))
        return
    cache = checked_inputs(manifest)
    rows, leads, aggregates, reference_rows, response_rows = [], [], [], [], []
    counts = {}
    for name in protocol['models']:
        folder = DEST/name
        runtime = json.loads((folder/'runtime.json').read_text(encoding='utf-8'))
        assert runtime['groups_completed'] == 80 and runtime['forecasts'] == 7680
        assert runtime['parameter_sha256_before'] == runtime['parameter_sha256_after']
        assert runtime['protocol_sha256'] == sha(DEST/'protocol.json')
        assert runtime['input_manifest_sha256'] == sha(DEST/'input_manifest.json')
        assert runtime['fine_tuning'] is False and runtime['residual_prediction'] is False
        assert runtime['final_output_adds_reference'] is False
        probes = json.loads((folder/'input_response_check.json').read_text(encoding='utf-8'))
        assert len(probes['checks']) == 2
        for c in probes['checks']:
            fields = c['static_field_response']
            assert max(fields[x]['prediction_P50_max_change_kw'] for x in ['model', 'hub_height_m']) > 1e-4
            for field, values in fields.items():
                response_rows.append({'model': name, 'farm': c['farm'], 'field': field, **values,
                                      'interpretation': 'Input retention diagnostic; not accuracy or causal attribution'})
        for g in manifest['groups']:
            file = folder/f'{g["key"]}.parquet'
            receipt = json.loads(file.with_suffix('.json').read_text(encoding='utf-8'))
            assert receipt['output_sha256'] == sha(file)
            assert receipt['input_sha256'] == g['input_sha256'] and receipt['M_input_sha256'] == g['M_input_sha256']
            assert receipt['parameter_sha256'] == runtime['parameter_sha256_before']
            s, m = pd.read_parquet(file), pd.read_parquet(M/name/file.name)
            for frame in [s, m]:
                for col in ['origin', 'timestamp']:
                    frame[col] = pd.to_datetime(frame[col], utc=True).dt.as_unit('ns')
            pd.testing.assert_frame_equal(s[['origin', 'timestamp', 'actual']], m[['origin', 'timestamp', 'actual']])
            assert len(s) == 96*144 and s.origin.nunique() == 96
            assert s.groupby('origin').size().eq(144).all()
            assert not s.duplicated(['origin', 'timestamp']).any()
            assert s.timestamp.eq(s.origin+pd.to_timedelta(s.lead_step*10, unit='min')).all()
            np.testing.assert_array_equal(s.lead_step, np.tile(np.arange(1,145), 96))
            data = cache[g['key']]
            np.testing.assert_array_equal(s.origin.astype('int64'), np.repeat(data['origins'], 144))
            np.testing.assert_array_equal(s.actual, data['actual'].ravel())
            np.testing.assert_array_equal(s.reference_kw, data['reference'].ravel())
            qcols = [f'p{round(q*100):02d}' for q in runtime['levels']]
            assert np.isfinite(s[qcols]).all().all()
            sm, mm, ref = point_score(s), point_score(m), point_score(s, 'reference_kw')
            assert sm['points'] == mm['points'] == ref['points'] and sm['points'] > 0
            ids = {k: g[k] for k in ['farm', 'turbine', 'target', 'history_days']}
            row = {**ids, 'model': name, 'parameters': runtime['parameters'], **sm,
                   'M_MAE': mm['MAE'], 'M_RMSE': mm['RMSE'], 'reference_MAE': ref['MAE'], 'reference_RMSE': ref['RMSE'],
                   'nRMSE_pct': sm['RMSE']/2050*100, 'WQL9': wql(s, COMMON), 'WQL11': wql(s, FULL),
                   'origins': 96, 'prediction_failure_rate_pct': 0.0,
                   'quantile_crossing_pct': float((np.diff(s[qcols].to_numpy(), axis=1) < -1e-4).any(axis=1).mean()*100),
                   'P50_out_of_bounds_pct': float((s.p50.lt(0) | s.p50.gt(2050)).mean()*100)}
            valid = s[np.isfinite(s.actual)]
            for coverage, lower, upper in [(80, 'p10', 'p90'), (90, 'p05', 'p95')]:
                row[f'coverage{coverage}_pct'] = float(valid.actual.between(valid[lower], valid[upper]).mean()*100) if lower in s and upper in s else np.nan
                row[f'width{coverage}'] = float((valid[upper]-valid[lower]).mean()) if lower in s and upper in s else np.nan
            rows.append(row)
            if name == protocol['models'][0]:
                reference_rows.append({**ids, **ref, 'origins': 96})
            for low, high in [(0,1), (1,6), (6,12), (12,24)]:
                mask = s.lead_step.gt(low*6) & s.lead_step.le(high*6)
                a, b, p = point_score(s[mask]), point_score(m[mask]), point_score(s[mask], 'reference_kw')
                leads.append({**ids, 'model': name, 'lead_band': f'({low},{high}]h', **a,
                              'M_MAE': b['MAE'], 'M_RMSE': b['RMSE'], 'reference_MAE': p['MAE'], 'reference_RMSE': p['RMSE']})
            for minutes in [30,60]:
                joined = s.assign(M_p50=m.p50.to_numpy(), bin=(s.lead_step-1)//(minutes//10))
                blocks = joined.groupby(['origin', 'bin']).agg(actual=('actual','mean'), p50=('p50','mean'),
                            M_p50=('M_p50','mean'), reference_kw=('reference_kw','mean'), count=('actual','count'))
                blocks = blocks[blocks['count'].eq(minutes//10)]
                a,b,p = point_score(blocks),point_score(blocks,'M_p50'),point_score(blocks,'reference_kw')
                aggregates.append({**ids, 'model': name, 'interval_minutes': minutes, **a,
                                   'M_MAE': b['MAE'], 'M_RMSE': b['RMSE'], 'reference_MAE': p['MAE'], 'reference_RMSE': p['RMSE'],
                                   'interval_forecasts': 'N/A: marginal quantiles only, no joint paths'})
        counts[name] = runtime['forecasts']
        print(f'Paired, labels checked, independently scored: {name}', flush=True)
    turbine = pd.DataFrame(rows)
    assert len(turbine) == 480
    turbine.to_csv(DEST/'turbine_metrics.csv', index=False, encoding='utf-8-sig')
    pd.DataFrame(leads).to_csv(DEST/'lead_metrics.csv', index=False, encoding='utf-8-sig')
    pd.DataFrame(aggregates).to_csv(DEST/'aggregated_metrics.csv', index=False, encoding='utf-8-sig')
    responses = pd.DataFrame(response_rows)
    responses.to_csv(DEST/'static_response_checks.csv', index=False, encoding='utf-8-sig')
    reference = pd.DataFrame(reference_rows)
    reference.to_csv(DEST/'reference_turbine_metrics.csv', index=False, encoding='utf-8-sig')
    reference.groupby(['farm','history_days'])[['MAE','RMSE']].mean().reset_index().to_csv(
        DEST/'reference_farm_metrics.csv', index=False, encoding='utf-8-sig')
    cols = ['MAE','RMSE','M_MAE','M_RMSE','reference_MAE','reference_RMSE','nRMSE_pct','WQL9','WQL11',
            'coverage80_pct','width80','coverage90_pct','width90','prediction_failure_rate_pct','quantile_crossing_pct','P50_out_of_bounds_pct']
    farm = turbine.groupby(IDS)[cols].mean().reset_index()
    assert len(farm) == 48
    previous = pd.read_csv(M/'farm_metrics.csv')
    merged = farm.merge(previous[IDS+['MAE','RMSE']], on=IDS, validate='one_to_one', suffixes=('','_original_M'))
    assert len(merged) == 48
    np.testing.assert_allclose(merged.M_MAE, merged.MAE_original_M, rtol=1e-12, atol=1e-9)
    np.testing.assert_allclose(merged.M_RMSE, merged.RMSE_original_M, rtol=1e-12, atol=1e-9)
    farm['MAE_improvement_vs_M_pct'] = (1-farm.MAE/farm.M_MAE)*100
    farm['RMSE_improvement_vs_M_pct'] = (1-farm.RMSE/farm.M_RMSE)*100
    farm.to_csv(DEST/'farm_metrics.csv', index=False, encoding='utf-8-sig')
    matrices = {}
    for metric in ['MAE', 'RMSE']:
        values = []
        for name in ['Kelmarsh','Penmanshiel']:
            for model in ORDER:
                part = farm[farm.farm.eq(name)&farm.model.eq(model)].set_index('history_days')
                values.append([name,model,float(part.loc[7,'M_'+metric]),*[float(part.loc[d,metric]) for d in [1,2,3,7]]])
        matrices[metric] = values
    write_json(DEST/'report_data.json', {'matrices': matrices, 'complete_M_plus_S': False, 'residual_prediction': False,
        'static_usage': protocol['physics']['static_usage'], 'forecasts_per_model': 7680})
    brief = farm[farm.history_days.eq(7)][['farm','model','M_MAE','MAE','MAE_improvement_vs_M_pct','M_RMSE','RMSE','RMSE_improvement_vs_M_pct','reference_MAE','reference_RMSE']]
    brief.to_csv(DEST/'加入参考功率_7天对照.csv', index=False, encoding='utf-8-sig')
    check = {'models_complete': protocol['models'], 'models_pending': [], 'complete_M_plus_S': False,
        'forecasts_per_model': counts, 'forecasts': sum(counts.values()), 'prediction_rows': sum(counts.values())*144,
        'scored_points': int(turbine.points.sum()), 'turbine_metric_rows': len(turbine), 'farm_metric_rows': len(farm),
        'original_M_inputs_retained_exactly': True, 'same_M_labels_origins_and_valid_points': True,
        'future_reference_from_available_weather_under_original_assumptions': True,
        'direct_power_target': True, 'residual_prediction': False, 'final_output_adds_reference': False,
        'all_weights_unchanged': True, 'independent_sklearn_MAE_RMSE': True, 'source_M_farm_metrics_reproduced': True,
        'reference_does_not_depend_on_history_length': True, 'failed_forecasts': 0,
        'MAE_improved_settings': int((farm.MAE < farm.M_MAE).sum()), 'total_settings': 48,
        'MAE_improvement_range_pct': [float(farm.MAE_improvement_vs_M_pct.min()),float(farm.MAE_improvement_vs_M_pct.max())],
        'static_retention_diagnostics': 'See static_response_checks.csv; reference-input change and model-output change are separate. Pure rating scale may vanish.',
        'probabilistic_aggregation': 'N/A: marginal quantiles only. No fabricated CRPS or aggregate intervals.',
        'scope': '20 turbines, four preselected issue dates in2023, four history lengths, power only; not full-year or fine-tuning.'}
    write_json(DEST/'verification.json', check)
    lines = [
        'M增加物理参考功率：冻结模型评测结果',
        '原M全部输入保留，新增参考功率一条序列，目标仍是实际功率。没有微调、残差预测或参考功率相加。',
        '范围：两场20台，2023年2/5/8/11月8日每日24次起报，1/2/3/7天输入，一次预测未来24小时144点。',
        f'完成六模型共{check["forecasts"]:,}次预测，{check["prediction_rows"]:,}条逐点输出。失败预测0。',
        f'48个“风场×模型×历史长度”设置中，MAE改善{check["MAE_improved_settings"]}个，其余{48-check["MAE_improved_settings"]}个变差或持平。',
        f'MAE降低比例范围：{check["MAE_improvement_range_pct"][0]:.2f}%至{check["MAE_improvement_range_pct"][1]:.2f}%。正数为改善，负数为变差。',
        '逐机算误差再在场内等权平均，MAE/RMSE单位kW。所有新旧比较使用相同起报与有效实测标签。',
        '以下为7天输入的MAE（原M → M＋参考功率）：',
    ]
    for name in ['Kelmarsh','Penmanshiel']:
        lines.append(name)
        part = brief[brief.farm.eq(name)].set_index('model')
        lines += [f'  {model}: {part.loc[model,"M_MAE"]:.2f} → {part.loc[model,"MAE"]:.2f}' for model in ORDER]
        lines.append(f'  单独使用物理参考功率：MAE {part.reference_MAE.iloc[0]:.2f}，RMSE {part.reference_RMSE.iloc[0]:.2f}')
    lines += [
        '原M复现、输入逐值核对、输出144步、权重不变及独立sklearn评分检查通过。',
        '本次仅检验冻结推理下新增输入的效果。四个起报日不足以证明全年稳定提升，未做显著性检验。',
        '在两场接入测试中，改变机型或高度会影响预测；额定功率缩放未保证被模型保留，直径未独立使用，因此不称完整M＋S。',
        '完整数值见Excel及farm_metrics.csv；概率指标、分提前量与聚合点预测指标见对应CSV。物理公式和时间假设见“方法与边界.txt”。',
    ]
    (DEST/'结果说明.txt').write_text('\n'.join(lines)+'\n', encoding='utf-8')
    print(brief.to_string(index=False), flush=True)
    print(json.dumps(check, ensure_ascii=False), flush=True)
    plot_results(farm)


def plot_results(farm):
    font = 'C:/Windows/Fonts/msyh.ttc'
    font_manager.fontManager.addfont(font)
    plt.rcParams.update({'font.family': font_manager.FontProperties(fname=font).get_name(), 'axes.unicode_minus': False,
        'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.axisbelow': True})
    fig, axes = plt.subplots(2,2,figsize=(15.5,8.2))
    for i,name in enumerate(['Kelmarsh','Penmanshiel']):
        part = farm[farm.farm.eq(name)&farm.history_days.eq(7)].set_index('model').reindex(ORDER)
        x = np.arange(len(ORDER))
        for j,metric in enumerate(['MAE','RMSE']):
            ax = axes[i,j]
            a = ax.bar(x-.19,part['M_'+metric],.34,color='#607D94',label='原M：历史＋气象＋天气预报')
            b = ax.bar(x+.19,part[metric],.34,color='#D58B31',label='M＋参考功率：新增一个输入')
            ax.bar_label(a,fmt='%.1f',padding=3,fontsize=8)
            ax.bar_label(b,fmt='%.1f',padding=3,fontsize=8)
            ax.set_xticks(x,ORDER,rotation=15,fontsize=9)
            ax.set_title(f'{name} 功率 {metric}',pad=10)
            ax.set_ylabel('误差（kW）')
            ax.set_ylim(0,max(part['M_'+metric].max(),part[metric].max())*1.22)
            ax.grid(axis='y',alpha=.2)
    handles,labels = axes[0,0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='upper center',bbox_to_anchor=(.5,.895),ncol=2,frameon=False)
    fig.suptitle('冻结模型：增加物理参考功率后，误差怎样变化？',fontsize=17,fontweight='bold',y=.99)
    fig.text(.5,.94,'7天历史｜全20台、2023年四个固定起报日｜逐机评分后场内等权平均',ha='center',color='#536A7A')
    fig.text(.5,.018,'模型直接预测实际功率；没有残差相加。参考功率来自原有GEFS＋机型曲线＋轮毂高度＋密度修正。',ha='center',fontsize=9,color='#536A7A')
    fig.subplots_adjust(top=.79,bottom=.12,hspace=.50,wspace=.24)
    fig.savefig(DEST/'加入参考功率_指标对照.png',dpi=180)
    plt.close(fig)
    plot_forecast_case()
    from export_reference_forecast_panels import export_panels
    export_panels()


def plot_forecast_case():
    font = 'C:/Windows/Fonts/msyh.ttc'
    font_manager.fontManager.addfont(font)
    plt.rcParams.update({'font.family': font_manager.FontProperties(fname=font).get_name(), 'axes.unicode_minus': False,
        'font.size': 10, 'axes.spines.top': False, 'axes.spines.right': False, 'axes.axisbelow': True})
    fig,axes = plt.subplots(1,2,figsize=(13.5,4.9))
    origin = pd.Timestamp('2023-02-08T00:00Z')
    for ax,name in zip(axes,['Kelmarsh','Penmanshiel']):
        file = f'{name}_WT02_power_kw_7d.parquet'
        s,m = pd.read_parquet(DEST/'Chronos-2'/file),pd.read_parquet(M/'Chronos-2'/file)
        s = s[s.origin.eq(origin)].sort_values('lead_step')
        m = m[m.origin.eq(origin)].sort_values('lead_step')
        np.testing.assert_array_equal(s.actual,m.actual)
        x = s.lead_step/6
        ax.plot(x,s.actual,color='#193140',lw=1.7,label='实测功率')
        ax.plot(x,m.p50,color='#607D94',lw=1.6,ls='--',label='原M预测')
        ax.plot(x,s.p50,color='#D58B31',lw=1.5,label='M＋参考功率预测')
        ax.plot(x,s.reference_kw,color='#389B91',lw=1.2,ls=':',label='物理参考功率')
        ax.set_title(name+' WT02',pad=10)
        ax.set_xlabel('提前量（小时）');ax.set_ylabel('功率（kW）')
        ax.set_xlim(0,24);ax.set_xticks([0,6,12,18,24]);ax.grid(alpha=.2)
    handles,labels = axes[0].get_legend_handles_labels()
    fig.legend(handles,labels,loc='upper center',bbox_to_anchor=(.5,.855),ncol=4,frameon=False)
    fig.suptitle('Chronos-2固定案例：原M与增加参考功率后的预测',fontsize=16,fontweight='bold',y=.985)
    fig.text(.5,.90,'2023-02-08 00:00 UTC起报｜7天历史｜原生P50，每10分钟一点',ha='center',fontsize=10,color='#536A7A')
    fig.text(.5,.015,'沿用先前固定案例，未按本次误差挑图；参考曲线只是额外输入，不是最终预测的加数。',ha='center',fontsize=9,color='#536A7A')
    fig.subplots_adjust(top=.70,bottom=.17,wspace=.25)
    fig.savefig(DEST/'加入参考功率_预测对照.png',dpi=180)
    plt.close(fig)


if __name__ == '__main__':
    main()

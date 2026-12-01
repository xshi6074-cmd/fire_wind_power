"""Evaluate signed residual forecasts AFTER adding the fixed weather reference."""
import json
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from prepare_multivariate import ROOT,OUT as M,sha,write_json
from prepare_residual_input import DEST,DIRECT
from score_comparison import point_score,wql,COMMON,FULL

ORDER=['TimesFM-3.0','Timestral-209M','Timestral-123M','Chronos-2','Timestral-28M','Timestral-5M']
IDS=['farm','target','history_days','model']


def audit_inputs(manifest):
    originals={g['key']:g for g in json.loads((DIRECT/'input_manifest.json').read_text(encoding='utf-8'))['groups']}
    cache={}
    for g in manifest['groups']:
        rfile,dfile=DEST/g['input_path'],DIRECT/originals[g['key']]['input_path']
        assert sha(rfile)==g['input_sha256'] and sha(dfile)==g['direct_input_sha256']
        with np.load(rfile) as a,np.load(dfile) as b:
            for k in ['past','known','actual','origins','past_names','known_names','history_weather_inits','future_weather_inits']:
                np.testing.assert_array_equal(a[k],b[k])
            n=144*g['history_days']
            expected=(b['histories'].astype(np.float64)-b['known'][:,-1,:n].astype(np.float64)).astype(np.float32)
            np.testing.assert_array_equal(a['histories'],expected)
            np.testing.assert_array_equal(a['power_histories'],b['histories'])
            np.testing.assert_array_equal(np.isnan(a['histories']),np.isnan(b['histories']))
            assert np.nanmax(np.abs(a['histories'].astype(np.float64)+a['known'][:,-1,:n]-a['power_histories']))<.001
            np.testing.assert_array_equal(a['actual_residual'],a['actual'].astype(np.float64)-a['known'][:,-1,-144:].astype(np.float64))
            assert (a['future_weather_inits']+6*3600*10**9<=a['origins'][:,None]).all()
            cache[g['key']]={k:a[k].copy() for k in ['actual','actual_residual','origins']}
            cache[g['key']]['reference']=a['known'][:,-1,-144:].copy()
    assert len(cache)==80
    return cache


def main():
    protocol=json.loads((DEST/'protocol.json').read_text(encoding='utf-8'))
    manifest=json.loads((DEST/'input_manifest.json').read_text(encoding='utf-8'))
    assert protocol['residual_prediction'] and protocol['final_output_adds_reference']
    assert not protocol['fine_tuning'] and not protocol['complete_M_plus_S']
    assert manifest['source_direct_manifest_sha256']==sha(DIRECT/'input_manifest.json')
    if '--plots-only' in sys.argv:
        assert json.loads((DEST/'verification.json').read_text())['models_pending']==[]
        plot_metrics(pd.read_csv(DEST/'farm_metrics.csv'))
        from export_residual_forecasts import export_curves
        export_curves()
        return
    cache=audit_inputs(manifest);rows=[];leads=[];aggregates=[];counts={}
    for model in protocol['models']:
        folder=DEST/model;runtime=json.loads((folder/'runtime.json').read_text())
        assert runtime['groups_completed']==80 and runtime['forecasts']==7680
        assert runtime['parameter_sha256_before']==runtime['parameter_sha256_after']
        assert runtime['protocol_sha256']==sha(DEST/'protocol.json')
        assert runtime['input_manifest_sha256']==sha(DEST/'input_manifest.json')
        assert runtime['residual_prediction'] and runtime['final_output_adds_reference']
        assert runtime['native_nonnegative_target_clipping'] is False and runtime['final_power_clipping'] is False
        support=json.loads((folder/'support_check.json').read_text())
        assert len(support['checks'])==2 and all(c['negative_constant_check_max_P50']<0 for c in support['checks'])
        qcols=[f'p{round(q*100):02d}' for q in runtime['levels']]
        for g in manifest['groups']:
            file=folder/f'{g["key"]}.parquet';receipt=json.loads(file.with_suffix('.json').read_text())
            assert receipt['output_sha256']==sha(file) and receipt['input_sha256']==g['input_sha256']
            assert receipt['parameter_sha256']==runtime['parameter_sha256_before']
            dfile,mfile=DIRECT/model/file.name,M/model/file.name
            assert json.loads(dfile.with_suffix('.json').read_text())['output_sha256']==sha(dfile)
            assert json.loads(mfile.with_suffix('.json').read_text())['sha256']==sha(mfile)
            r,d,m=pd.read_parquet(file),pd.read_parquet(dfile),pd.read_parquet(mfile)
            for frame in [r,d,m]:
                for k in ['origin','timestamp']:frame[k]=pd.to_datetime(frame[k],utc=True).dt.as_unit('ns')
            for other in [d,m]:pd.testing.assert_frame_equal(r[['origin','timestamp','actual']],other[['origin','timestamp','actual']])
            assert len(r)==96*144 and r.groupby('origin').size().eq(144).all()
            assert not r.duplicated(['origin','timestamp']).any()
            np.testing.assert_array_equal(r.lead_step,np.tile(np.arange(1,145),96))
            assert r.timestamp.eq(r.origin+pd.to_timedelta(r.lead_step*10,unit='min')).all()
            a=cache[g['key']]
            np.testing.assert_array_equal(r.origin.astype('int64'),np.repeat(a['origins'],144))
            np.testing.assert_array_equal(r.actual,a['actual'].ravel())
            np.testing.assert_array_equal(r.reference_kw,a['reference'].ravel())
            np.testing.assert_array_equal(r.reference_kw,d.reference_kw)
            assert np.isfinite(r[qcols+['residual_'+q for q in qcols]]).all().all()
            for q in qcols:np.testing.assert_allclose(r[q],r['residual_'+q].astype(np.float64)+r.reference_kw,rtol=0,atol=1e-10)
            rr,dd,mm=point_score(r),point_score(d),point_score(m)
            assert rr['points']==dd['points']==mm['points'] and rr['points']>0
            raw=r[['residual_p50']].copy();raw['actual']=a['actual_residual'].ravel()
            rs=point_score(raw,'residual_p50')
            np.testing.assert_allclose([rr['MAE'],rr['RMSE']],[rs['MAE'],rs['RMSE']],rtol=0,atol=1e-9)
            ref=point_score(r,'reference_kw');ids={k:g[k] for k in ['farm','turbine','target','history_days']}
            row={**ids,'model':model,'parameters':runtime['parameters'],**rr,'D_MAE':dd['MAE'],'D_RMSE':dd['RMSE'],
                'M_MAE':mm['MAE'],'M_RMSE':mm['RMSE'],'reference_MAE':ref['MAE'],'reference_RMSE':ref['RMSE'],
                'nRMSE_pct':rr['RMSE']/2050*100,'WQL9':wql(r,COMMON),'WQL11':wql(r,FULL),'origins':96,
                'prediction_failure_rate_pct':0.,'negative_residual_P50_pct':float(r.residual_p50.lt(0).mean()*100),
                'P50_below_zero_pct':float(r.p50.lt(0).mean()*100),'P50_above_rated_pct':float(r.p50.gt(2050).mean()*100),
                'P50_out_of_bounds_pct':float((r.p50.lt(0)|r.p50.gt(2050)).mean()*100),
                'D_P50_out_of_bounds_pct':float((d.p50.lt(0)|d.p50.gt(2050)).mean()*100),
                'M_P50_out_of_bounds_pct':float((m.p50.lt(0)|m.p50.gt(2050)).mean()*100),
                'quantile_crossing_pct':float((np.diff(r[qcols].to_numpy(),axis=1)<-1e-4).any(axis=1).mean()*100)}
            valid=r[np.isfinite(r.actual)]
            for coverage,lower,upper in [(80,'p10','p90'),(90,'p05','p95')]:
                row[f'coverage{coverage}_pct']=float(valid.actual.between(valid[lower],valid[upper]).mean()*100) if lower in r else np.nan
                row[f'width{coverage}']=float((valid[upper]-valid[lower]).mean()) if lower in r else np.nan
            rows.append(row)
            for low,high in [(0,1),(1,6),(6,12),(12,24)]:
                mask=r.lead_step.gt(low*6)&r.lead_step.le(high*6)
                a0,b0,c0=point_score(r[mask]),point_score(d[mask]),point_score(m[mask])
                leads.append({**ids,'model':model,'lead_band':f'({low},{high}]h',**a0,'D_MAE':b0['MAE'],'D_RMSE':b0['RMSE'],'M_MAE':c0['MAE'],'M_RMSE':c0['RMSE']})
            for minutes in [30,60]:
                joined=r.assign(D_p50=d.p50.to_numpy(),M_p50=m.p50.to_numpy(),bin=(r.lead_step-1)//(minutes//10))
                blocks=joined.groupby(['origin','bin']).agg(actual=('actual','mean'),p50=('p50','mean'),D_p50=('D_p50','mean'),M_p50=('M_p50','mean'),count=('actual','count'))
                blocks=blocks[blocks['count'].eq(minutes//10)]
                a0,b0,c0=point_score(blocks),point_score(blocks,'D_p50'),point_score(blocks,'M_p50')
                aggregates.append({**ids,'model':model,'interval_minutes':minutes,**a0,'D_MAE':b0['MAE'],'D_RMSE':b0['RMSE'],'M_MAE':c0['MAE'],'M_RMSE':c0['RMSE'],
                    'interval_forecasts':'N/A: no joint paths, marginal quantiles not averaged into intervals'})
        counts[model]=runtime['forecasts'];print('Verified residual add-back and scored '+model,flush=True)
    turbine=pd.DataFrame(rows);assert len(turbine)==480
    turbine.to_csv(DEST/'turbine_metrics.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(leads).to_csv(DEST/'lead_metrics.csv',index=False,encoding='utf-8-sig')
    pd.DataFrame(aggregates).to_csv(DEST/'aggregated_metrics.csv',index=False,encoding='utf-8-sig')
    cols=[k for k in turbine.columns if k not in ['farm','turbine','target','history_days','model','parameters','points','origins']]
    farm=turbine.groupby(IDS)[cols].mean().reset_index();assert len(farm)==48
    for source,prefix in [(DIRECT,'D_'),(M,'M_')]:
        previous=pd.read_csv(source/'farm_metrics.csv')
        paired=farm.merge(previous[IDS+['MAE','RMSE']],on=IDS,validate='one_to_one',suffixes=('','_source'))
        assert len(paired)==48
        for metric in ['MAE','RMSE']:np.testing.assert_allclose(paired[prefix+metric],paired[metric+'_source'],rtol=1e-12,atol=1e-9)
    for metric in ['MAE','RMSE']:
        for prefix in ['D','M']:farm[f'{metric}_improvement_vs_{prefix}_pct']=(1-farm[metric]/farm[prefix+'_'+metric])*100
    farm.to_csv(DEST/'farm_metrics.csv',index=False,encoding='utf-8-sig')
    readable=farm.rename(columns={'farm':'风场','model':'模型','history_days':'输入天数',
        'M_MAE':'原M_MAE_kW','D_MAE':'直接组_MAE_kW','MAE':'残差组_MAE_kW',
        'MAE_improvement_vs_D_pct':'MAE相对直接组降低百分比',
        'M_RMSE':'原M_RMSE_kW','D_RMSE':'直接组_RMSE_kW','RMSE':'残差组_RMSE_kW',
        'P50_out_of_bounds_pct':'残差组低于0或高于额定的百分比'})
    readable[['风场','模型','输入天数','原M_MAE_kW','直接组_MAE_kW','残差组_MAE_kW','MAE相对直接组降低百分比',
        '原M_RMSE_kW','直接组_RMSE_kW','残差组_RMSE_kW','残差组低于0或高于额定的百分比']].to_csv(
        DEST/'全窗口三组对照.csv',index=False,encoding='utf-8-sig')
    matrices={}
    for metric in ['MAE','RMSE']:
        matrix=[]
        for name in ['Kelmarsh','Penmanshiel']:
            for model in ORDER:
                part=farm[farm.farm.eq(name)&farm.model.eq(model)].set_index('history_days')
                matrix.append([name,model,float(part.loc[7,'D_'+metric]),*[float(part.loc[days,metric]) for days in [1,2,3,7]]])
        matrices[metric]=matrix
    write_json(DEST/'report_data.json',{'matrices':matrices,'complete_M_plus_S':False,'residual_prediction':True})
    seven=farm[farm.history_days.eq(7)]
    seven.to_csv(DEST/'残差组_7天三组对照.csv',index=False,encoding='utf-8-sig')
    check={'models_complete':protocol['models'],'models_pending':[],'forecasts_per_model':counts,
        'forecasts':sum(counts.values()),'prediction_rows':sum(counts.values())*144,'scored_points':int(turbine.points.sum()),
        'turbine_metric_rows':480,'farm_metric_rows':48,'same_labels_origins_valid_points_as_M_and_direct':True,
        'same_direct_covariates_and_reference':True,'all_quantiles_equal_raw_residual_plus_reference':True,
        'residual_and_final_power_MAE_RMSE_translation_identity':True,'independent_sklearn_MAE_RMSE':True,
        'original_M_and_direct_farm_metrics_reproduced':True,'all_weights_unchanged':True,'fine_tuning':False,
        'signed_residuals_preserved':True,'native_nonnegative_target_clipping':False,'final_power_clipping':False,
        'failed_forecasts':0,'complete_M_plus_S':False,'MAE_improved_vs_direct':int((farm.MAE<farm.D_MAE).sum()),
        'MAE_improved_vs_M':int((farm.MAE<farm.M_MAE).sum()),'total_settings':48,
        'MAE_improvement_vs_direct_range_pct':[float(farm.MAE_improvement_vs_D_pct.min()),float(farm.MAE_improvement_vs_D_pct.max())],
        'MAE_improved_vs_direct_by_history':{str(days):int(((farm.history_days==days)&(farm.MAE<farm.D_MAE)).sum()) for days in [1,2,3,7]},
        'scope':'20 turbines, four fixed issue dates in2023, four histories. Frozen signed residual target; actual-power scoring after deterministic add-back.'}
    write_json(DEST/'verification.json',check)
    lines=['残差组结果：模型预测实际功率-Pref，最后加回Pref；六模型均未训练。',
        '原M使用历史功率、历史气象和天气预报；直接组在此基础上增加Pref，仍直接预测实际功率。',
        '过去气象、未来天气预报、参考功率、起报和实际功率真值与直接组相同。',
        '历史目标改为残差，原始功率另存审计，不作为重复输入。残差允许负值，最终功率未裁剪。',
        '20台、四固定起报日、1/2/3/7天输入，未来24h144点。共46,080次预测，失败0。',
        f'48设置中，MAE优于直接组{check["MAE_improved_vs_direct"]}个，优于原M {check["MAE_improved_vs_M"]}个。',
        '指标均评价加回后的实际功率，MAE/RMSE单位kW，先逐机评分再场内等权平均。',
        '七天MAE，按“原M / 直接组 / 残差组”列出：']
    for name in ['Kelmarsh','Penmanshiel']:
        part=seven[seven.farm.eq(name)].set_index('model');lines.append(name)
        lines += [f'  {model}: {part.loc[model,"M_MAE"]:.2f} / {part.loc[model,"D_MAE"]:.2f} / {part.loc[model,"MAE"]:.2f}' for model in ORDER]
    lines += ['原M及直接组复算、同标签、加回恒等式、负残差、权重不变与独立评分核对通过。',
        '字段P50_out_of_bounds_pct仅统计预测低于0或高于2050kW的比例，不是完整物理一致性认证。',
        '时间可用性假设、制造商曲线及物理近似沿用直接组。四个起报日不代表全年，未做显著性检验。',
        '残差预测不意味着已使用全部静态资料；本组仍不称完整M＋S。']
    lines.append('分输入长度看，优于直接组的组合数：'+ '，'.join(f'{days}天{check["MAE_improved_vs_direct_by_history"][str(days)]}/12' for days in [1,2,3,7])+'。')
    if (seven.MAE_improvement_vs_D_pct<0).all():
        lines.append(f'7天输入的MAE全部升高，升幅{-seven.MAE_improvement_vs_D_pct.max():.2f}%—{-seven.MAE_improvement_vs_D_pct.min():.2f}%；最终P50低于0或高于2050kW的场均比例为{seven.P50_out_of_bounds_pct.min():.2f}%—{seven.P50_out_of_bounds_pct.max():.2f}%。')
    (DEST/'结果说明.txt').write_text('\n'.join(lines)+'\n',encoding='utf-8')
    print(seven[['farm','model','M_MAE','D_MAE','MAE','MAE_improvement_vs_D_pct','P50_out_of_bounds_pct']].to_string(index=False),flush=True)
    print(json.dumps(check,ensure_ascii=False),flush=True)
    plot_metrics(farm)
    from export_residual_forecasts import export_curves
    export_curves()


def plot_metrics(farm):
    font='C:/Windows/Fonts/msyh.ttc';font_manager.fontManager.addfont(font)
    plt.rcParams.update({'font.family':font_manager.FontProperties(fname=font).get_name(),'axes.unicode_minus':False,'font.size':11})
    fig,axes=plt.subplots(2,2,figsize=(13.5,8.8))
    for i,name in enumerate(['Kelmarsh','Penmanshiel']):
        part=farm[farm.farm.eq(name)&farm.history_days.eq(7)].set_index('model').reindex(ORDER)
        for j,metric in enumerate(['MAE','RMSE']):
            ax=axes[i,j];values=part[['M_'+metric,'D_'+metric,metric]].to_numpy()
            ax.imshow(values,aspect='auto',cmap='Blues',vmin=0,vmax=float(np.max(values))*1.4)
            ax.set_xticks([0,1,2],['原M','直接组：M＋参考','残差组：加回后'],fontsize=10)
            ax.set_yticks(range(6),ORDER,fontsize=10)
            ax.set_title(f'{name} 功率 {metric}（kW）',fontsize=13,pad=11)
            for row in range(6):
                for col in range(3):
                    color='#FFFFFF' if values[row,col]>.84*float(values.max()) else '#172D3E'
                    ax.text(col,row,f'{values[row,col]:.2f}',ha='center',va='center',fontsize=12,color=color,fontweight='bold' if col==int(np.argmin(values[row])) else 'normal')
            ax.tick_params(length=0)
            for spine in ax.spines.values():spine.set_visible(False)
    fig.suptitle('六个冻结模型：原M、直接预测与残差预测的误差',fontsize=18,fontweight='bold',y=.98)
    fig.text(.5,.928,'7天输入，20台、四个固定起报日；逐机评分后场内等权平均。数值越小越好，同行最小值加粗。',ha='center',fontsize=11,color='#536A7A')
    fig.text(.5,.018,'残差组评价加回参考功率后的最终预测；允许负残差，未裁剪最终功率。未进行微调。',ha='center',fontsize=10,color='#536A7A')
    fig.subplots_adjust(left=.14,right=.985,top=.84,bottom=.09,wspace=.43,hspace=.37)
    fig.savefig(DEST/'残差组_三组指标对照.png',dpi=170);plt.close(fig)
    span=float(farm.MAE_improvement_vs_D_pct.abs().max());span=max(span,1e-8)
    fig,axes=plt.subplots(1,2,figsize=(13.5,5.8))
    for ax,name in zip(axes,['Kelmarsh','Penmanshiel']):
        values=farm[farm.farm.eq(name)].pivot(index='model',columns='history_days',values='MAE_improvement_vs_D_pct').reindex(index=ORDER,columns=[1,2,3,7]).to_numpy()
        im=ax.imshow(values,aspect='auto',cmap='RdBu',vmin=-span,vmax=span)
        ax.set_xticks(range(4),['1天','2天','3天','7天']);ax.set_yticks(range(6),ORDER,fontsize=10)
        ax.set_title(name,fontsize=14,pad=10);ax.set_xlabel('输入历史长度')
        for row in range(6):
            for col in range(4):
                value=values[row,col]
                ax.text(col,row,f'{value:+.1f}%',ha='center',va='center',fontsize=11,color='white' if abs(value)>.55*span else '#172D3E')
        ax.tick_params(length=0)
        for spine in ax.spines.values():spine.set_visible(False)
    fig.suptitle('残差组相对直接组：不同输入长度的MAE变化',fontsize=18,fontweight='bold',y=.98)
    fig.text(.5,.90,'正数表示MAE降低、残差组更好；负数表示MAE升高。每格使用相同风场、模型和输入长度。',ha='center',fontsize=11,color='#536A7A')
    fig.subplots_adjust(left=.13,right=.985,top=.78,bottom=.23,wspace=.47)
    cax=fig.add_axes([.32,.095,.40,.025]);fig.colorbar(im,cax=cax,orientation='horizontal',label='MAE降低比例（%）')
    fig.savefig(DEST/'残差组_各输入长度MAE变化.png',dpi=170);plt.close(fig)


if __name__=='__main__':main()

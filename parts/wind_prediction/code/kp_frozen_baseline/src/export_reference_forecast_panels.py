"""Export all six frozen models' saved power curves, without rerunning inference."""
import json
import sys
import zipfile
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from prepare_multivariate import ROOT, OUT as M, sha, write_json

DEST=ROOT/'outputs/physical_reference_seasonal_v1'
OUT=DEST/'forecast_panels'
MODELS=['TimesFM-3.0','Timestral-209M','Timestral-123M','Chronos-2','Timestral-28M','Timestral-5M']
FARMS=['Kelmarsh','Penmanshiel']
DAYS=[1,2,3,7]
ORIGIN=pd.Timestamp('2023-02-08T00:00Z')
COLORS=['#D78B2B','#A33D69','#7957AE','#0098AA','#568932','#5978B5']


def load_cases():
    check=json.loads((DEST/'verification.json').read_text(encoding='utf-8'))
    assert check['models_pending']==[] and check['all_weights_unchanged']
    cases={};sources={}
    for farm in FARMS:
        for days in DAYS:
            first=None
            for model in MODELS:
                name=f'{farm}_WT02_power_kw_{days}d.parquet'
                newfile,oldfile=DEST/model/name,M/model/name
                newhash,oldhash=sha(newfile),sha(oldfile)
                assert newhash==json.loads(newfile.with_suffix('.json').read_text())['output_sha256']
                assert oldhash==json.loads(oldfile.with_suffix('.json').read_text())['sha256']
                a,b=pd.read_parquet(newfile),pd.read_parquet(oldfile)
                for frame in [a,b]:
                    frame['origin']=pd.to_datetime(frame.origin,utc=True).dt.as_unit('ns')
                    frame['timestamp']=pd.to_datetime(frame.timestamp,utc=True).dt.as_unit('ns')
                a=a[a.origin.eq(ORIGIN)].sort_values('lead_step').reset_index(drop=True)
                b=b[b.origin.eq(ORIGIN)].sort_values('lead_step').reset_index(drop=True)
                assert len(a)==len(b)==144
                pd.testing.assert_frame_equal(a[['origin','timestamp','lead_step','actual']],b[['origin','timestamp','lead_step','actual']])
                np.testing.assert_array_equal(a.lead_step,np.arange(1,145))
                assert a.timestamp.eq(ORIGIN+pd.to_timedelta(a.lead_step*10,unit='min')).all()
                assert np.isfinite(a[['p50','reference_kw']]).all().all() and np.isfinite(b.p50).all()
                if first is not None:
                    pd.testing.assert_frame_equal(a[['timestamp','actual','reference_kw']],first)
                else:first=a[['timestamp','actual','reference_kw']].copy()
                cases[farm,days,model]=(a,b)
                sources[f'{model}/{name}']={'M_plus_reference_sha256':newhash,'original_M_sha256':oldhash}
    return cases,sources


def limits(cases,farm,days):
    values=[]
    for model in MODELS:
        a,b=cases[farm,days,model]
        values.extend([a.actual.to_numpy(),a.p50.to_numpy(),b.p50.to_numpy(),a.reference_kw.to_numpy()])
    x=np.concatenate(values);lo=min(0,float(np.nanmin(x)));hi=float(np.nanmax(x))
    return lo-.025*(hi-lo),hi+.075*(hi-lo)


def export_panels():
    OUT.mkdir(exist_ok=True)
    font='C:/Windows/Fonts/msyh.ttc';font_manager.fontManager.addfont(font)
    plt.rcParams.update({'font.family':font_manager.FontProperties(fname=font).get_name(),
        'font.size':12,'axes.unicode_minus':False,'axes.spines.top':False,'axes.spines.right':False,
        'axes.axisbelow':True})
    cases,sources=load_cases();images=[]
    for farm in FARMS:
        for days in DAYS:
            fig,axes=plt.subplots(3,2,figsize=(14.5,10.8))
            ylim=limits(cases,farm,days)
            for ax,model in zip(axes.flat,MODELS):
                a,b=cases[farm,days,model];x=a.lead_step/6
                lines=[(a.actual,'实测功率','#193140','-',1.7),
                       (b.p50,'原M预测','#607D94','--',1.5),
                       (a.p50,'M＋参考功率预测','#D58B31','-',1.6),
                       (a.reference_kw,'物理参考功率','#389B91',':',1.3)]
                for y,label,color,style,width in lines:ax.plot(x,y,label=label,color=color,ls=style,lw=width)
                # Drawn vertices are the saved points, without smoothing or interpolation.
                for line,(y,*_) in zip(ax.lines,lines):
                    np.testing.assert_array_equal(line.get_xdata(),x)
                    np.testing.assert_array_equal(line.get_ydata(),y)
                ax.set_title(model,fontsize=14,pad=8)
                ax.set_xlim(0,24);ax.set_xticks([0,6,12,18,24]);ax.set_ylim(*ylim)
                ax.set_xlabel('提前量（小时）',fontsize=11);ax.set_ylabel('功率（kW）',fontsize=11)
                ax.tick_params(labelsize=10);ax.grid(alpha=.22)
            handles,labels=axes.flat[0].get_legend_handles_labels()
            fig.suptitle(f'{farm} WT02：全部六模型的预测对照',fontsize=20,fontweight='bold',y=.99)
            fig.text(.5,.952,f'2023-02-08 00:00 UTC起报　输入{days}天　预测24小时，每10分钟一点　模型曲线为P50（中位数）',ha='center',fontsize=12,color='#536A7A')
            fig.legend(handles,labels,loc='upper center',bbox_to_anchor=(.5,.921),ncol=4,frameon=False,fontsize=12)
            fig.text(.5,.017,'同一固定案例，六模型使用相同实测值和坐标范围；参考功率仅作额外输入。',ha='center',fontsize=11,color='#536A7A')
            fig.subplots_adjust(left=.068,right=.985,top=.846,bottom=.075,hspace=.48,wspace=.17)
            file=OUT/f'{farm}_全部六模型_{days}天.png';fig.savefig(file,dpi=160);plt.close(fig);images.append(file)
    fig,axes=plt.subplots(2,1,figsize=(14.5,9.0))
    for ax,farm in zip(axes,FARMS):
        a,_=cases[farm,7,MODELS[0]];x=a.lead_step/6
        ax.plot(x,a.actual,label='实测功率',color='#193140',lw=2.0,zorder=10)
        for model,color in zip(MODELS,COLORS):
            a,_=cases[farm,7,model]
            line,=ax.plot(x,a.p50,label=model,color=color,lw=1.45)
            np.testing.assert_array_equal(line.get_ydata(),a.p50)
        ax.plot(x,a.reference_kw,label='物理参考功率',color='#7C8B8D',lw=1.35,ls=':')
        ax.set_title(f'{farm} WT02',fontsize=14,pad=8)
        ax.set_xlim(0,24);ax.set_xticks([0,6,12,18,24]);ax.set_ylim(*limits(cases,farm,7))
        ax.set_ylabel('功率（kW）');ax.set_xlabel('提前量（小时）');ax.grid(alpha=.22)
    handles,labels=axes[0].get_legend_handles_labels()
    fig.suptitle('全部六模型预测总览：M＋物理参考功率',fontsize=20,fontweight='bold',y=.99)
    fig.text(.5,.945,'2023-02-08 00:00 UTC起报　7天历史　未来24小时，每10分钟一点　P50（中位数）预测',ha='center',fontsize=12,color='#536A7A')
    fig.legend(handles,labels,loc='upper center',bbox_to_anchor=(.5,.91),ncol=4,frameon=False,fontsize=11)
    fig.text(.5,.016,'总览叠加新增输入后的六模型；原M与新预测的逐模型对照见各场六格图。此固定案例不代表总体平均误差。',ha='center',fontsize=10,color='#536A7A')
    fig.subplots_adjust(left=.085,right=.985,top=.765,bottom=.087,hspace=.52)
    file=OUT/'全部六模型_折线总览_7天.png';fig.savefig(file,dpi=160);plt.close(fig);images.append(file)
    # Contact sheet is for visual review of all eight case layouts.
    fig,axes=plt.subplots(4,2,figsize=(16,22))
    for ax,file in zip(axes.flat,images[:8]):
        ax.imshow(plt.imread(file));ax.axis('off');ax.set_title(file.stem,fontsize=13)
    fig.tight_layout();fig.savefig(OUT/'contact_sheet.png',dpi=100);plt.close(fig)
    note='\n'.join([
        '全部六模型功率预测折线图',
        '包括TimesFM-3.0、Chronos-2及Timestral的209M/123M/28M/5M四个尺寸。',
        '总览图叠加7天历史条件下六模型加入参考功率后的预测。',
        '八张六格图覆盖Kelmarsh与Penmanshiel的1/2/3/7天历史，每图六个模型。',
        '每个小图包含实测、原M预测、M增加参考功率后的预测和物理参考功率。',
        '均沿用2023-02-08 00:00 UTC起报、WT02固定案例，预测未来24小时的144个10分钟点。',
        'P50为模型预测的中位数。所有曲线直接来自已保存结果，未重新训练、推理、平滑或改变评分。',
        '这是案例曲线，不是全年或全场平均曲线；总体表现仍以完整配对MAE/RMSE为准。',
    ])+'\n'
    (OUT/'折线图说明.txt').write_text(note,encoding='utf-8')
    record={'models':MODELS,'farms':FARMS,'turbine':2,'history_days':DAYS,'origin_utc':str(ORIGIN),
        'forecast_steps':144,'step_minutes':10,'source_files_checked':len(sources)*2,
        'source_prediction_sha256':sources,'drawn_series_checked_against_saved_values':True,
        'same_M_and_new_labels_origins_timestamps':True,'no_model_rerun':True,'no_smoothing':True,
        'images':{f.name:sha(f) for f in images},'manual_visual_review':False}
    write_json(OUT/'verification.json',record)
    print(json.dumps({'images':len(images),'source_files_checked':len(sources)*2,'output':str(OUT)},ensure_ascii=False),flush=True)
    return images


def package_curves():
    record=json.loads((OUT/'verification.json').read_text(encoding='utf-8'))
    assert record['manual_visual_review'] is True and len(record['images'])==9
    files=[OUT/name for name in record['images']]+[OUT/'折线图说明.txt',OUT/'verification.json']
    for name,value in record['images'].items():assert sha(OUT/name)==value
    file=DEST/'全部六模型_折线图包.zip'
    with zipfile.ZipFile(file,'w',compression=zipfile.ZIP_DEFLATED) as z:
        for source in files:z.write(source,source.name)
    with zipfile.ZipFile(file) as z:
        assert z.testzip() is None and len(z.namelist())==11
        for source in files:assert z.read(source.name)==source.read_bytes()
    info={'archive':file.name,'files':11,'zip_integrity':True,'sha256':sha(file),'bytes':file.stat().st_size}
    write_json(OUT/'archive_verification.json',info)
    print(json.dumps(info,ensure_ascii=False),flush=True)


if __name__=='__main__':
    if '--package-only' in sys.argv:package_curves()
    else:export_panels()

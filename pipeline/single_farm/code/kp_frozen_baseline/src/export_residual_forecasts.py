"""All-model curve comparisons on the unchanged preselected example."""
import json
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager
from prepare_multivariate import OUT as M,sha,write_json
from prepare_residual_input import DEST,DIRECT

MODELS=['TimesFM-3.0','Timestral-209M','Timestral-123M','Chronos-2','Timestral-28M','Timestral-5M']
FARMS=['Kelmarsh','Penmanshiel'];DAYS=[1,2,3,7]
ORIGIN=pd.Timestamp('2023-02-08T00:00Z')


def export_curves():
    OUT=DEST/'forecast_panels';OUT.mkdir(exist_ok=True)
    font='C:/Windows/Fonts/msyh.ttc';font_manager.fontManager.addfont(font)
    plt.rcParams.update({'font.family':font_manager.FontProperties(fname=font).get_name(),'font.size':11,
        'axes.unicode_minus':False,'axes.spines.top':False,'axes.spines.right':False,'axes.axisbelow':True})
    sources={};images=[]
    for farm in FARMS:
        for days in DAYS:
            cases={};extrema=[];first=None
            for model in MODELS:
                name=f'{farm}_WT02_power_kw_{days}d.parquet';frames=[]
                for root,kind,key in [(M,'original_M','sha256'),(DIRECT,'direct','output_sha256'),(DEST,'residual','output_sha256')]:
                    file=root/model/name;value=sha(file)
                    assert value==json.loads(file.with_suffix('.json').read_text())[key]
                    sources[f'{kind}/{model}/{name}']=value
                    frame=pd.read_parquet(file)
                    for c in ['origin','timestamp']:frame[c]=pd.to_datetime(frame[c],utc=True).dt.as_unit('ns')
                    frame=frame[frame.origin.eq(ORIGIN)].sort_values('lead_step').reset_index(drop=True)
                    assert len(frame)==144
                    np.testing.assert_array_equal(frame.lead_step,np.arange(1,145))
                    frames.append(frame)
                m,d,r=frames
                for other in [m,d]:pd.testing.assert_frame_equal(r[['origin','timestamp','actual']],other[['origin','timestamp','actual']])
                np.testing.assert_allclose(r.p50,r.residual_p50.astype(np.float64)+r.reference_kw,rtol=0,atol=1e-10)
                if first is None:first=r[['actual','reference_kw']].copy()
                else:pd.testing.assert_frame_equal(r[['actual','reference_kw']],first)
                cases[model]=(m,d,r)
                extrema.extend([m.p50.to_numpy(),d.p50.to_numpy(),r.p50.to_numpy(),r.actual.to_numpy(),r.reference_kw.to_numpy()])
            values=np.concatenate(extrema);low=min(0,float(np.nanmin(values)));high=float(np.nanmax(values));span=high-low
            fig,axes=plt.subplots(3,2,figsize=(14.5,10.8))
            for ax,model in zip(axes.flat,MODELS):
                m,d,r=cases[model];x=r.lead_step/6
                lines=[(r.actual,'实测功率','#193140','-',1.8),
                    (m.p50,'原M','#929CA5','--',1.1),
                    (d.p50,'直接组','#527FA3','--',1.5),
                    (r.p50,'残差组（加回后）','#D58B31','-',1.6),
                    (r.reference_kw,'物理参考功率','#389B91',':',1.25)]
                for y,label,color,style,width in lines:ax.plot(x,y,label=label,color=color,ls=style,lw=width)
                for line,(y,*_) in zip(ax.lines,lines):
                    np.testing.assert_array_equal(line.get_xdata(),x)
                    np.testing.assert_array_equal(line.get_ydata(),y)
                ax.set_title(model,fontsize=14,pad=8)
                ax.set_xlim(0,24);ax.set_xticks([0,6,12,18,24]);ax.set_ylim(low-.03*span,high+.075*span)
                ax.set_xlabel('提前量（小时）',fontsize=11);ax.set_ylabel('功率（kW）',fontsize=11)
                ax.tick_params(labelsize=10);ax.grid(alpha=.22)
            handles,labels=axes.flat[0].get_legend_handles_labels()
            fig.suptitle(f'{farm} WT02：六模型的直接预测与残差预测',fontsize=20,fontweight='bold',y=.99)
            fig.text(.5,.952,f'2023-02-08 00:00 UTC起报　输入{days}天　预测24小时，每10分钟一点　最终功率P50',ha='center',fontsize=12,color='#536A7A')
            fig.legend(handles,labels,loc='upper center',bbox_to_anchor=(.5,.921),ncol=5,frameon=False,fontsize=11)
            fig.text(.5,.017,'残差组为预测残差加回参考功率后的结果；未裁剪最终功率。固定案例不代表总体成绩。',ha='center',fontsize=11,color='#536A7A')
            fig.subplots_adjust(left=.068,right=.985,top=.846,bottom=.075,hspace=.48,wspace=.17)
            file=OUT/f'{farm}_全部六模型_残差对照_{days}天.png';fig.savefig(file,dpi=160);plt.close(fig);images.append(file)
    fig,axes=plt.subplots(4,2,figsize=(16,22))
    for ax,file in zip(axes.flat,images):
        ax.imshow(plt.imread(file));ax.axis('off');ax.set_title(file.stem,fontsize=13)
    fig.tight_layout();fig.savefig(OUT/'contact_sheet.png',dpi=100);plt.close(fig)
    write_json(OUT/'verification.json',{'models':MODELS,'farms':FARMS,'history_days':DAYS,'turbine':2,'origin_utc':str(ORIGIN),
        'source_files_checked':len(sources),'source_sha256':sources,'same_actuals_timestamps':True,
        'plotted_values_equal_saved_forecasts':True,'all_residual_curves_are_after_reference_addback':True,
        'final_power_clipping':False,'images':{f.name:sha(f) for f in images},'manual_visual_review':False})
    print('Exported all six residual models, both farms and four history lengths',flush=True)


if __name__=='__main__':export_curves()

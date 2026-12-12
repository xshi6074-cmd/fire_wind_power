from pathlib import Path
import json, shutil
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
o=Path('outputs/wind_delivery_20261212');o.mkdir(exist_ok=True)
r=Path('outputs/review_20261211')
plt.rcParams.update({'font.family':'Microsoft YaHei','axes.unicode_minus':False,'svg.fonttype':'path'})
def save(fig,name):
 fig.tight_layout()
 for ext in ['png','svg']:fig.savefig(o/f'{name}.{ext}',dpi=190,bbox_inches='tight')
 plt.close(fig)
x=json.loads(Path('seasonal-study/delivery_summary.json').read_text())
rows=[]
for j in x['plan']:
 i=x['items'][j['id']];f=j['farm'];s=i.get('summary');p=i.get('power_score',{})
 row={k:v for k,v in j.items() if k!='deps'};row['H']=j['H']//6
 row['season']={2:'冬',5:'春',8:'夏',11:'秋'}.get(int(j.get('report_start','0000-01')[5:7]),'')
 row['status']='完成' if s or (j['kind']=='source' and i.get('pipeline')) else '缺测阻塞'
 row['wind_points']=row['power_points']=0
 if s:
  for m in ['nwp','qkvo_pred','pred']:
   a=s[m]['farms'][f];row['wind_'+m]=a['overall']['rmse'];row['wind_points']=sum(v['n_points'] for v in a['turbines'].values())
   b=p.get(m,{}).get('farms',{}).get(f,{})
   row['power_'+m]=b.get('rmse');row['power_points']=b.get('n_points',0)
  row['power_note']='' if row['power_points'] else ('无全机组共同有效评分点' if p else 'P10在拟合期有效配对不足')
 rows.append(row)
from evidence_v3 import plotstyle,patch_seasons,directions,weather,seasonfig
a=pd.DataFrame(rows);patch_seasons(a)
assert a.wind_pred.notna().sum()==81 and a.power_pred.notna().sum()==81
def heat(ax,m,title,lim):
 v=m.to_numpy(float);ax.set_facecolor('#edeff2')
 im=ax.imshow(v,aspect='auto',cmap='RdBu',norm=TwoSlopeNorm(vmin=-lim,vcenter=0,vmax=lim))
 ax.set_xticks(range(len(m.columns)),m.columns,rotation=30,ha='right',fontsize=8)
 ax.set_yticks(range(len(m.index)),m.index,fontsize=8);ax.set_title(title)
 for (i,j),z in np.ndenumerate(v):
  ax.text(j,i,'—' if np.isnan(z) else f'{z:+.1f}',ha='center',va='center',fontsize=8,color='white' if abs(z)>lim*.6 else '#182d3c')
 return im
pair=[]
for _,t in a[a.kind.isin(['zero','adapt'])].iterrows():
 for d in ([14,30] if t.kind=='zero' else [int(t.D)]):
  b=a[(a.kind=='cold')&(a.farm==t.farm)&(a.season==t.season)&(a.H==t.H)&(a.D==d)].iloc[0]
  p=dict(farm=t.farm,season=t.season,H=t.H,D=d,kind=t.kind,run=t.id,control=b.id)
  for metric in ['wind','power']:
   y,z=b[metric+'_pred'],t[metric+'_pred']
   p[metric+'_cold']=y;p[metric+'_transfer']=z
   p[metric+'_gain']=100*(1-z/y) if pd.notna(z) and pd.notna(y) and y>0 else np.nan
  pair.append(p)
b=pd.DataFrame(pair);b.to_csv(o/'season_transfer.csv',index=False,encoding='utf-8-sig')
for metric,label in [('wind','风速'),('power','功率')]:
 fig,axs=plt.subplots(2,2,figsize=(13,7))
 for col,f in enumerate(['Kelmarsh','Penmanshiel']):
  d=a[(a.kind=='cold')&(a.farm==f)].copy()
  d['budget']=d.D.astype(int).astype(str)+'天 / '+d.H.astype(str)+'h'
  d['gain']=100*(1-d[metric+'_pred']/d[metric+'_nwp'])
  m=d.pivot(index='season',columns='budget',values='gain').reindex(columns=[f'{dd}天 / {hh}h' for dd in (14,30) for hh in (1,4,24)]).reindex(['冬','春','夏','秋'])
  heat(axs[0,col],m,f+'｜当季训练相对天气基准 (%)',60)
  d=b[b.farm==f].copy();d['budget']=d.D.astype(str)+'天 / '+d.H.astype(str)+'h'
  d['route']=d.season.map({'夏':'春→夏','秋':'夏→秋'})+d.kind.map({'zero':' 零适配','adapt':' 继续微调'})
  heat(axs[1,col],d.pivot(index='route',columns='budget',values=metric+'_gain').reindex(columns=m.columns).reindex(['春→夏 零适配','春→夏 继续微调','夏→秋 零适配','夏→秋 继续微调']), '相对同预算当季训练 (%)',max(10,np.nanmax(abs(b[metric+'_gain']))))
 fig.suptitle(label+'｜正值表示 RMSE 降低，横线表示无可用评分')
 save(fig,'season_'+metric)
corr=pd.read_csv(r/'correlations_all.csv')
fig,axs=plt.subplots(1,4,figsize=(17,9),sharey=True)
corr['变量说明']=corr['变量说明'].replace({'dagree_pos':'预报风速上升的成员比例','dagree_neg':'预报风速下降的成员比例','du_mean':'东西风分量平均变化','dv_mean':'南北风分量平均变化','speed_mean':'中心点预报平均风速','speed_q10':'中心点预报风速10%分位','speed_q90':'中心点预报风速90%分位','lap':'风速空间拉普拉斯量','pgrad':'气压空间梯度','tgrad':'温度空间梯度','dir_mean':'平均风向'})
features=corr[['feature','变量说明']].drop_duplicates('feature').set_index('feature')['变量说明']
for ax,(scale,seg) in zip(axs,[(t,s) for t in ['实测未来10min变化','实测未来3h变化'] for s in ['train','holdout']]):
 d=corr[(corr['尺度']==scale)&(corr.segment==seg)]
 cols=[(f,k) for f in ['Kelmarsh','Penmanshiel'] for k in ['signed','abs']]
 m=np.array([d[d.farm==f].set_index('feature').reindex(features.index)['rho_'+k] for f,k in cols]).T
 im=ax.imshow(m,aspect='auto',cmap='RdBu',vmin=-.5,vmax=.5)
 ax.set_xticks(range(4),['K 方向','K 幅度','P 方向','P 幅度'],rotation=35,ha='right')
 ax.set_yticks(range(len(features)),features,fontsize=8)
 ax.set_title(scale.replace('实测未来','')+' / '+{'train':'训练探索','holdout':'留出复核'}[seg])
 for ij,z in np.ndenumerate(m):
  if abs(z)>=.10:ax.text(ij[1],ij[0],f'{z:+.2f}',ha='center',va='center',fontsize=7)
fig.subplots_adjust(left=.23,right=.88,bottom=.10,top=.92,wspace=.10);fig.colorbar(im,cax=fig.add_axes([.905,.16,.013,.70]),label='Spearman ρ')
for ext in ['png','svg']:fig.savefig(o/f'correlation_screen.{ext}',dpi=190,bbox_inches='tight')
plt.close(fig)

for name in ['correlations_all.csv','correlation_top20.csv','correlation_forest.png','event_frequency.png']:shutil.copy2(r/name,o/name)
p=Path.home()/'Desktop/wind_agent_export_20261210/data/physical'
for n in ['farm_features.csv','farm_similarity.json','real_farm_climate_subfeatures.csv','feature_provenance.csv']:shutil.copy2(p/n,o/n)
sim=json.loads((p/'farm_similarity.json').read_text())['pairs']
fig,axs=plt.subplots(1,2,figsize=(11,4),sharex=True)
for f,ax in zip(['Kelmarsh','Penmanshiel'],axs):
 q=sorted([(next(v for v in z['pair'] if v!=f),z['group_distance']['climate']) for z in sim.values() if f in z['pair']],key=lambda x:x[1])
 ax.barh([z[0] for z in q],[z[1] for z in q],color=['#007f86']+['#b7c2cc']*(len(q)-1));ax.invert_yaxis();ax.set_title(f);ax.set_xlabel('长期风况差异分数（越小越相近）')
 for i,(_,v) in enumerate(q):ax.text(v+.02,i,f'{v:.2f}',va='center')
 ax.set_xlim(0,max(z['group_distance']['climate'] for z in sim.values())*1.15)
save(fig,'source_screen')
plotstyle();directions();weather();seasonfig(a,b)
pd.DataFrame({'dynamic_pct':[0,25,50,100,None],'mps':[2.605,2.523,2.678,2.683,2.693],'n':[3,3,1,2,1],'method':['smooth','mix25','mix50','dynamic','target_only']}).to_csv(o/'synthetic.csv',index=False)
w=pd.read_csv(r/'wind.csv');w=w[w.method.isin(['qkvo_full','output_full','joint_full','qkvo_lora'])]
w.to_csv(o/'full_weight_supplement.csv',index=False,encoding='utf-8-sig')
t=w.pivot(index=['farm','D','H'],columns='method',values='rmse').reset_index()
def table(q):return q.to_html(index=False,na_rep='—',float_format=lambda v:f'{v:.3f}',border=0)
def fig(n,caption):return f'<figure><img src="{n}.png"><figcaption>{caption} · <a href="{n}.svg">矢量图</a></figcaption></figure>'
from evidence_v3 import load,csv
q=[]
for f,g in load('grid_v3.json').items():
 for conf,z in g['configs'].items():
  d,h=map(int,conf.split('-'));v=pd.DataFrame(z['series']);v['farm']=f;v['D']=d;v['H']=h;v['turbine']=g['turbine']
  start=pd.Timestamp(g['date'],tz='UTC')
  v['origin']=start+pd.to_timedelta(v.index//(6*h)*h,unit='h')
  v['valid_time']=start+pd.to_timedelta((v.index+1)*10,unit='min')
  q.append(v)
csv(pd.concat(q),'three_days')
shutil.copy2('seasonal-study/snap_v3.json',o/'grid_snapshots.json')
(o/'coverage.html').write_text('''<!doctype html><meta charset="utf-8"><title>P 场评分口径</title><style>body{max-width:780px;margin:50px auto;font:16px/1.9 Microsoft YaHei;color:#19384c}</style><h2>Penmanshiel 春秋评分</h2><p>每次起报的每个预测步单独匹配实测与预测。春季 12–14 台、秋季 13–14 台。没有实测的机组双边同时排除。缺模型输出的机组使用同批次天气预报，按各自训练期的曲线换算功率。10 号机春季只观察到非正净功率，预测发电取零，保留实测的负值。</p><p>pred 为修正后，qkvo_pred 为残差微调，nwp 为天气基准。风速按机组分别计算 RMSE 后等权平均，功率按同一时刻的可测机组求和后计算 RMSE。</p><p>无前缀的功率列为主图口径。n 表示起报与预测步的组合数。min_obs、max_obs 是每点有实测的机组数范围，coverage 是其中有模型输出的机组点占比，min、max 是回退前可用模型台数。full_ 要求所有机组真值齐备，仍允许天气回退。common_ 只加总有模型输出且有实测的机组，不回退。wind_n 为有实测的风速点数，wind_model_n 为其中有模型输出的点数。season_all 中 wind_original_ 为仅用模型有效窗口的旧评分。</p><a href="power_coverage.csv">查看逐组数据</a>''',encoding='utf8')
exec(Path('seasonal-study/report_v3.txt').read_text(encoding='utf8'))

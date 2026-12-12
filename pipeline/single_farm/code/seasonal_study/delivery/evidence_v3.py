from pathlib import Path
import json,numpy as np,pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
root=Path(__file__).parent
o=Path('outputs/wind_delivery_20261212')
def save(fig,name):
 for ext in ['png','svg']:fig.savefig(o/f'{name}.{ext}',dpi=190,bbox_inches='tight',pad_inches=.22)
 plt.close(fig)
def csv(x,name):
 x.to_csv(o/f'{name}.csv',index=False,encoding='utf-8-sig')
def load(name):return json.loads((root/name).read_bytes())
names={'kelmarsh':'Kelmarsh','penmanshiel':'Penmanshiel','hill_of_towie':'Hill of Towie','sdwpf':'SDWPF','lahauteborne':'La Haute Borne'}
sites=list(names.values());farms=sites[:2]
ink='#17384c';teal='#00867e';warm='#d85b3a';blue='#4474b3'
def plotstyle():
 plt.rcParams.update({'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.edgecolor':'#b7c7cd','axes.labelcolor':ink,'text.color':ink,'xtick.color':ink,'ytick.color':ink,'ytick.major.size':0})
def directions():
 r=[]
 for f in sorted(Path('repo-branch-cleanup/pipeline/source_transfer/results/era5_transfer_20261209').glob('matrix*seed*.json')):
  for k,z in json.loads(f.read_bytes()).items():
   a,b=k.split('->');gain=100*(1-z['source_init']/z['target_only'])
   assert abs(gain+z['delta_pct'])<.001
   r.append(dict(source=names[a],target=names[b],seed=int(f.stem[-1]),file=f.name,**z,gain=gain))
 raw=pd.DataFrame(r);assert len(raw)==52 and not raw.duplicated(['source','target','seed']).any()
 csv(raw,'transfer_by_seed')
 x=raw.groupby(['source','target'],as_index=False).agg(gain=('gain','mean'),sd=('gain','std'),n=('gain','size'),source_init=('source_init','mean'),target_only=('target_only','mean'))
 old=pd.read_csv(Path.home()/'Desktop/wind_agent_export_20261210/data/physical/all_transfer_pairs.csv').drop(columns=['gain'])
 x=x.merge(old,validate='one_to_one');assert len(x)==20
 csv(x,'all_transfer_pairs')
 fig,ax=plt.subplots(figsize=(10.2,5.5),layout='constrained')
 m=x.pivot(index='source',columns='target',values='gain').loc[sites,sites]
 ax.imshow(m,cmap='RdBu',vmin=-5.2,vmax=5.2,aspect='auto')
 ax.set_xticks(range(5),sites);ax.xaxis.tick_top();ax.tick_params(length=0,pad=8);ax.set_yticks(range(5),sites)
 for (i,j),v in np.ndenumerate(m.values):
  if i==j:ax.text(j,i,'—',ha='center',va='center',color='#a9bbc7');continue
  cell=x[(x.source==sites[i])&(x.target==sites[j])].iloc[0]
  c='white' if abs(v)>2.8 else ink
  ax.text(j,i-.115,f'{v:+.2f}%',ha='center',va='center',fontsize=14,weight='bold',color=c)
  ax.text(j,i+.21,f'± {cell.sd:.2f}   n={cell.n}',ha='center',va='center',fontsize=9,color=c)
 ax.set_title('源场 ↓    目标场 →      相对仅用目标场训练的风速 RMSE 降幅',loc='left',pad=20,fontsize=15)
 ax.set_xlabel('蓝色为误差下降，红色为误差增大。每次独立计算降幅后取均值，± 为样本标准差（百分点）。',labelpad=13)
 save(fig,'teammate_transfer')
 (o/'source_transfer_status.md').write_text('# 跨场迁移复算\n\n每个随机种子的降幅 = 100 × (1 − source_init / target_only)。原矩阵 delta_pct 表示误差增幅。场均风速，24 h，目标场适配 30 天。\n\n原表位于 pipeline/source_transfer/results/era5_transfer_20261209/matrix*seed*.json。20 个有向对，共 52 次记录。Hill of Towie 相关方向各 2 次，其余各 3 次。\n\n以 Penmanshiel 为目标时，La Haute Borne 初始化平均降低 RMSE 2.78%，Hill of Towie 初始化平均增加 0.61%。',encoding='utf8')
 return x
def weather():
 src=pd.read_csv(root/'corr_v3.csv');src=src[src.split=='report'].copy()
 src['amp']=src.delta.abs()
 for k in ['origin','init']:src[k]=pd.to_datetime(src[k].astype('int64'),utc=True)
 csv(src,'input_origins')
 labels={'center':'中心点平均风速','grid':'9×9 区域平均风速','spread':'中心风速标准差','span':'中心风速 P90 − P10','change':'未来 3 h 变化的标准差','along':'顺风向风速梯度','across':'横风向风速梯度'}
 rows=[]
 for (f,h),g in src.groupby(['farm','h']):
  for k in labels:
   rows.append(dict(farm=f,H=h,n=len(g),feature=k,label=labels[k],**{t:g[k].corr(g[t],method='spearman') for t in ['future','delta','amp']}))
 rho=pd.DataFrame(rows);csv(rho,'input_correlations')
 fig,axes=plt.subplots(1,3,figsize=(13.4,4.35),sharey=True,layout='constrained')
 for ax,h in zip(axes,[1,4,24]):
  for i,(f,c) in enumerate(zip(farms,[teal,blue])):
   m=rho[(rho.farm==f)&(rho.H==h)].set_index('feature')
   for j,k in enumerate(labels):
    metric='delta' if k in ['center','grid','along','across'] else 'amp'
    y=j+i*.32;v=m.loc[k,metric]
    ax.plot([0,v],[y,y],color=c,lw=1.8,alpha=.6)
    ax.scatter(v,y,s=34,color=c,label=f if not j else None)
    ax.text(v+(.018 if v>=0 else -.018),y,f'{v:+.2f}',ha='right' if v<0 else 'left',va='center',fontsize=9,color=c)
  ax.axvline(0,color='#8697a2',lw=.8);ax.set_ylim(6.8,-.55);ax.set_xlim(-.34,.56);ax.set_title(f'{h} h',fontsize=14)
  ax.set_yticks(np.arange(7)+.16,[('幅度   ' if k in ['spread','span','change'] else '升降   ')+v for k,v in labels.items()])
  ax.grid(axis='x',alpha=.12);ax.set_xlabel('Spearman ρ')
 axes[0].legend(loc='lower right',fontsize=9,frameon=False)
 fig.suptitle('实际采用的天气输入与风速变化   /   每次起报取预测末点',fontsize=15)
 save(fig,'selected_inputs')
 data=load('grid_v3.json');rr=[]
 for f,g in data.items():
  for k,z in g['configs'].items():
   d,h=map(int,k.split('-'));s=z['scores']
   for m,v in s['wind'].items():
    b='center_field' if m=='grid' else 'center'
    rr.append(dict(farm=f,D=d,H=h,method=m,wind=v,power=s['power'][m],control=b,wind_gain=100*(1-v/s['wind'][b]),power_gain=100*(1-s['power'][m]/s['power'][b]),wind_points=s['wind_points'],power_points=s['power_points']))
 a=pd.DataFrame(rr);csv(a,'weather_scores')
 fig,axes=plt.subplots(1,3,figsize=(13,3.6),sharey=True,layout='constrained')
 for ax,h in zip(axes,[1,4,24]):
  m=a[(a.H==h)&a.method.isin(['grid_summary','members','grid'])].pivot(index=['farm','D'],columns='method',values='wind_gain')[['grid_summary','members','grid']]
  ax.imshow(m,cmap='RdBu',aspect='auto',vmin=-9,vmax=9)
  ax.set_title(f'{h} h');ax.set_xticks(range(3),['区域均值','集合统计','整张网格']);ax.set_yticks(range(4),[f'{f}  {d} 天' for f,d in m.index])
  for (i,j),v in np.ndenumerate(m.values):ax.text(j,i,f'{v:+.2f}%',ha='center',va='center',color='white' if abs(v)>5 else ink)
 fig.suptitle('引入天气信息后，逐机风速 RMSE 的降幅',fontsize=15)
 save(fig,'weather_gain')
 return rho
def patch_seasons(a):
 recover=load('recovered_v3.json');assert len(recover)==21
 csv(pd.DataFrame.from_dict(recover,orient='index').rename_axis('id').reset_index(),'power_coverage')
 for k,r in recover.items():
  ix=a.id==k;assert ix.sum()==1 and r['machines']==14
  for m in ['nwp','pred','qkvo_pred']:a.loc[ix,'power_'+m]=r[m]
  for m in ['nwp','pred','qkvo_pred']:
   a.loc[ix,'wind_original_'+m]=a.loc[ix,'wind_'+m]
   a.loc[ix,'wind_'+m]=r['wind_'+m]
  a.loc[ix,'wind_original_points']=a.loc[ix,'wind_points']
  a.loc[ix,'wind_points']=r['wind_n']
  a.loc[ix,'power_points']=r['n']
  a.loc[ix,'power_note']=f"实测 {r['min_obs']}–{r['max_obs']} 台，模型覆盖 {r['coverage']:.1%}，其余用天气基准"
 assert a.power_pred.count()==a.wind_pred.count()==81
 csv(a,'season_all')
def seasonfig(a,b):
 season=load('profile_available.json');p=pd.DataFrame(season['profile']);q=pd.DataFrame(season['adjacent']);csv(p,'season_profile');csv(q,'season_distance')
 fig,axes=plt.subplots(1,2,figsize=(11.8,3.55),layout='constrained')
 for ax,f in zip(axes,farms):
  y=q[q.farm==f].wind_wasserstein_ms.values
  ax.barh(range(4),y,color=['#cbd8df',teal,blue,'#cbd8df'],height=.56);ax.set_xlim(0,3.55);ax.set_yticks(range(4),['冬 → 春','春 → 夏','夏 → 秋','秋 → 冬']);ax.invert_yaxis()
  for j,v in enumerate(y):ax.text(v+.04,j,f'{v:.2f}',va='center')
  ax.set_title(f);ax.set_xlabel('风速分布距离（m/s）')
 save(fig,'season_selection')
 rr=[]
 for _,r in b[b.kind=='adapt'].iterrows():
  z=b[(b.kind=='zero')&(b.farm==r.farm)&(b.H==r.H)&(b.D==r.D)&(b.season==r.season)].iloc[0]
  row=dict(farm=r.farm,season=r.season,D=r.D,H=r.H)
  for k in ['wind','power']:
   row.update({k+'_cold':r[k+'_cold'],k+'_zero':z[k+'_transfer'],k+'_adapt':r[k+'_transfer'],k+'_zero_gain':z[k+'_gain'],k+'_adapt_gain':r[k+'_gain']})
  rr.append(row)
 t=pd.DataFrame(rr).sort_values(['farm','season','D','H']);csv(t,'three_routes')
 for k,label,unit in [('wind','风速','m/s'),('power','功率','kW')]:
  fig,axs=plt.subplots(2,2,figsize=(12.7,7.4),layout='constrained')
  for col,f in enumerate(farms):
   for line,s in enumerate(['夏','秋']):
    g=t[(t.farm==f)&(t.season==s)].sort_values(['D','H']);ax=axs[line,col]
    X=np.arange(6);ax.axvspan(2.5,5.5,color='#f2f7fa')
    for j,(m,color,title) in enumerate(zip(['cold','zero','adapt'],['#9aabb7',blue,teal],['当季微调','前季直接用','前季＋当季微调'])):
     vals=g[k+'_'+m].values
     bars=ax.bar(X+(j-1)*.27,vals,.25,color=color,label=title)
     ax.bar_label(bars,fmt='%.2f' if k=='wind' else '%.0f',fontsize=8,padding=3,rotation=90)
    ax.set_xticks(X,[f'{d}天\n{h}h' for d,h in zip(g.D,g.H)]);ax.set_title(f+'    '+('春 → 夏' if not line else '夏 → 秋'))
    ax.set_ylim(0,g[[k+'_'+m for m in ['cold','zero','adapt']]].max().max()*1.29)
    ax.set_ylabel('RMSE ('+unit+')');ax.set_axisbelow(True);ax.grid(axis='y',alpha=.15)
    if not line and not col:ax.legend(ncol=3,fontsize=8,loc='upper left',frameon=False)
  fig.suptitle('同场跨季 · '+label+'预测    /    前季直接使用的结果在两档天数下共用',fontsize=15)
  save(fig,'routes_'+k)
 return t

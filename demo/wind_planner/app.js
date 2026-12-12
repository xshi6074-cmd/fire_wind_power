'use strict';
const E=window.WIND_EVIDENCE||JSON.parse(document.getElementById('evidence').textContent),$=id=>document.getElementById(id);
const C={ink:'#183b50',muted:'#7d929f',grid:'#e4ecf2',target:'#397d9f',source:'#f2593e',nwp:'#9ba8b0',qkvo_pred:'#7697b5',pred:'#f2593e',truth:'#263f50',teal:'#138695'};
const state={farm:'Penmanshiel',D:14,H:24,step:1,loss:'wind',source:null,edits:{},decisions:{},route:'grid_summary',power:true,day:0,off:new Set()};
const S=(tag,attrs={},content='')=>`<${tag} ${Object.entries(attrs).map(([k,v])=>`${k}="${String(v).replace(/"/g,'&quot;')}"`).join(' ')}>${content}</${tag}>`;
const esc=x=>String(x).replace(/[&<>"']/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
const num=(x,n=2)=>Number(x).toLocaleString('en-US',{minimumFractionDigits:n,maximumFractionDigits:n});
const cfg=()=>E.cases[state.farm].configs[`${state.D}-${state.H}`];
const source=()=>E.source_candidates[state.farm].find(x=>x.name===state.source)||E.source_candidates[state.farm][0];
let svgSerial=0;
function svg(w,h,body,label=''){const arrowId='diagram-arrow-'+(++svgSerial);body=body.replaceAll('id="arr"',`id="${arrowId}"`).replaceAll('url(#arr)',`url(#${arrowId})`);return S('svg',{viewBox:`0 0 ${w} ${h}`,role:'img','aria-label':label},body)}
const text=(x,y,t,attrs={})=>S('text',{x,y,fill:C.muted,'font-size':11,...attrs},esc(t));
const line=(x1,y1,x2,y2,attrs={})=>S('line',{x1,y1,x2,y2,stroke:C.grid,...attrs});
const rect=(x,y,w,h,attrs={})=>S('rect',{x,y,width:w,height:h,...attrs});
function path(xs,ys,X,Y,maxGap=Infinity){let d='',newPart=true,last=null;xs.forEach((x,i)=>{let y=ys[i];if(y==null||!Number.isFinite(y)){newPart=true;last=null;return}if(last!=null&&x-last>maxGap)newPart=true;d+=(newPart?'M':'L')+X(x).toFixed(2)+','+Y(y).toFixed(2);newPart=false;last=x});return d}
function rangeTicks(max,n=4){return Array.from({length:n+1},(_,i)=>max*i/n)}
function horizontalBars(id,items,unit='',digits=2){
 const w=530,h=items.length*57+25,l=120,r=65,max=Math.max(...items.map(v=>v.v))*1.05;
 let body='';items.forEach((q,i)=>{const y=15+i*57;body+=text(l-12,y+17,q.label,{'text-anchor':'end',fill:C.ink,'font-size':11});body+=rect(l,y,(w-l-r)*q.v/max,25,{rx:2,fill:q.color||C.source});body+=text(l+(w-l-r)*q.v/max+8,y+18,num(q.v,digits),{fill:C.ink,'font-size':13});});
 $(id).innerHTML=svg(w,h,body,items.map(q=>`${q.label} ${num(q.v,digits)} ${unit}`).join('; '));
}
function currentKey(){return `${state.farm}-${state.D}-${state.H}`}
function showStep(step,scroll=true){
 state.step=Number(step);document.querySelectorAll('.stage').forEach((p,i)=>p.hidden=i+1!==state.step);
 document.querySelectorAll('[data-step]').forEach(b=>{const active=Number(b.dataset.step)===state.step;b.classList.toggle('active',active);b.setAttribute('aria-current',active?'step':'false')});
 const titles=['源场选择与合成预训练','现场数据与天气基准','风速预测与天气修正','逐机风速与发电功率','部署方案与实测效果'];
 const intros=['用风况筛选候选场，再对照迁入当前风场后的预测误差。','选择已有的天气和机组数据，查看同一训练预算下的输入方案。','先学习现场风速与预报的偏差，再用天气信息修正预测。','逐机拟合功率曲线，再把同一时刻的预测功率相加。','同一批起报、相同的观测点，逐步比较各项改进。'];
 $('stage-title').textContent=titles[state.step-1];$('stage-intro').textContent=state.step===4&&!state.power?'当前配置仅输出风速。':intros[state.step-1];
 if(scroll)window.scrollTo({top:innerWidth>900?0:document.querySelector('.floating-pipeline').offsetTop-9,behavior:matchMedia('(prefers-reduced-motion:reduce)').matches?'auto':'smooth'});
 $('chart-tooltip').hidden=true;
 $('case-stamp').innerHTML=state.step===1?'跨场 30 天适配<br>24 小时预测':'两场共同训练<br>2023 年 9–10 月评测';
 $('context-line').textContent=state.step===1?state.farm+' 目标场 / 独立迁移实验':state.farm+' / 现场 '+state.D+' 天 / 预测未来 '+state.H+' 小时';
}
function renderHeader(){
 const p=E.params[state.farm];
 document.querySelectorAll('[data-case]').forEach(b=>{const active=b.dataset.case===state.farm;b.classList.toggle('active',active);b.setAttribute('aria-pressed',active)});
 $('case-facts').innerHTML=`${p.n_turbines} 台机组 · ${num(p.n_turbines*2.05,1)} MW<br>轮毂高度 ${state.farm==='Kelmarsh'?'68.5 / 78.5':p.hub_height} m · 风轮 ${p.rotor_diameter} m`;
 $('context-line').textContent=`${state.farm} 案例 / ${state.D}天现场标签 / 预测未来${state.H}小时`;
 $('case-stamp').innerHTML=state.step===1?'跨场验证与合成实验': '两场共同训练<br>2023 年 9–10 月评测';
 $('budget-viz').innerHTML=Array.from({length:state.D},()=>'<i></i>').join('');
}
function renderSource(){
 const candidate=source(),a=E.features[state.farm],b=E.features[candidate.name];state.source=candidate.name;
 $('source-reason').textContent=candidate.name;sourceResult();
 $('candidate-rank').innerHTML=E.source_candidates[state.farm].map(s=>`<button data-source="${esc(s.name)}" class="${s.name===candidate.name?'active':''}">${esc(s.name)}<b>${num(s.difference,2)}</b></button>`).join('');
 document.querySelectorAll('[data-source]').forEach(btn=>btn.onclick=()=>{state.source=btn.dataset.source;renderSource()});
 const specs=[['平均风速','ws_mean','m/s',2],['较大变化幅度（99%分位）','ramp_q99','m/s',2],['24h后的持续性','ac144','相关系数',2],['月平均风速的变化范围','seasonal_amp','m/s',2]];
 $('source-feature-chart').innerHTML=specs.map(([title,key,unit,d])=>{const max=Math.max(a[key],b[key])*1.1;return `<div class="source-feature"><div class="feature-heading"><span>${title}</span><span class="feature-values"><span style="color:${C.target}">${num(a[key],d)}</span><small>/</small><span style="color:${C.source}">${num(b[key],d)}</span><small>${unit}</small></span></div><div class="feature-bars"><i style="width:${a[key]/max*100}%"></i><i style="width:${b[key]/max*100}%"></i></div></div>`}).join('');
 $('source-feature-note').textContent=`蓝色：${state.farm}；橙色：${candidate.name}。较大变化指相邻观测风速之差的绝对值；持续性越高，越能保留前一天风速高低的变化规律。`;
 const W=540,H=235,L=45,R=15,T=17,B=35,maxV=22,xs=Array.from({length:221},(_,i)=>i/10),pdf=(f,x)=>x===0?0:(f.weibull_k/f.weibull_A)*Math.pow(x/f.weibull_A,f.weibull_k-1)*Math.exp(-Math.pow(x/f.weibull_A,f.weibull_k));
 const ya=xs.map(x=>pdf(a,x)),yb=xs.map(x=>pdf(b,x)),maxY=Math.max(...ya,...yb)*1.1,X=x=>L+x/maxV*(W-L-R),Y=y=>H-B-y/maxY*(H-T-B);
 let body='';for(let t of [0,.05,.1,.15,.2]){if(t>maxY)continue;body+=line(L,Y(t),W-R,Y(t));body+=text(L-8,Y(t)+4,num(t,2),{'text-anchor':'end','font-size':10})}
 for(let x of [0,5,10,15,20])body+=text(X(x),H-13,x,{'text-anchor':'middle','font-size':10});
 body+=S('path',{d:path(xs,ya,X,Y)+`L${X(22)},${Y(0)}L${X(0)},${Y(0)}Z`,fill:C.target,'fill-opacity':.08});
 body+=S('path',{d:path(xs,yb,X,Y)+`L${X(22)},${Y(0)}L${X(0)},${Y(0)}Z`,fill:C.source,'fill-opacity':.07});
 body+=S('path',{d:path(xs,ya,X,Y),fill:'none',stroke:C.target,'stroke-width':2.4})+S('path',{d:path(xs,yb,X,Y),fill:'none',stroke:C.source,'stroke-width':2.5});
 body+=text(W-R,H-13,'m/s',{'text-anchor':'end','font-size':10});$('distribution-chart').innerHTML=svg(W,H,body,'历史风速拟合分布');
 $('distribution-legend').innerHTML=`<span><i class="line" style="background:${C.target}"></i>${state.farm}</span><span><i class="line coral"></i>${candidate.name}</span>`;
 const periods={'Kelmarsh':'2023年1–8月','Penmanshiel':'2023年1–8月','La Haute Borne':'2014–2015年','Hill of Towie':'2023年','SDWPF':'2020–2022年'};
 $('source-detail').innerHTML=`<p>风况差异分数使用平均风速、Weibull分布参数、较短时间波动、风切变、空气密度、日/月变化幅度、变化分位数、自相关及频谱形状。风向分布另计差异。每个量按预设物理尺度归一，再作均方根合成。</p><p>数据：${state.farm} ${periods[state.farm]}；${candidate.name} ${periods[candidate.name]}。风速分布图由这些观测拟合的Weibull参数生成。此处为长期场站画像；D14/30用于后续现场适配。</p><table><tr><th>已确定的场站条件</th><th>${state.farm}</th><th>${candidate.name}</th></tr><tr><td>机组数量</td><td>${a.n_turbines}</td><td>${b.n_turbines}</td></tr><tr><td>轮毂高度 / m</td><td>${a.hub_height_m}</td><td>${b.hub_height_m}</td></tr><tr><td>风轮直径 / m</td><td>${a.rotor_m}</td><td>${b.rotor_m}</td></tr><tr><td>距海岸 / km</td><td>${num(a.coast_km,1)}</td><td>${b.coast_km==null?'待补':num(b.coast_km,1)}</td></tr></table>`;
}
function renderLayout(){
 const p=E.params[state.farm],W=540,H=285,theta=Number($('wind-direction').value)*Math.PI/180;
 const xs=p.layout.map(t=>t.x),ys=p.layout.map(t=>t.y),span=Math.max(Math.max(...xs)-Math.min(...xs),Math.max(...ys)-Math.min(...ys))*1.27;
 const cx=(Math.max(...xs)+Math.min(...xs))/2,cy=(Math.max(...ys)+Math.min(...ys))/2,X=x=>W/2+(x-cx)/span*240,Y=y=>H/2-(y-cy)/span*240;
 let body=defs;for(let k=-3;k<=3;k++){body+=line(30,30+k*35+115,W-30,30+k*35+115,{stroke:'#edf2f6'});body+=line(W/2+k*65,15,W/2+k*65,H-10,{stroke:'#edf2f6'})}
 const dx=-Math.sin(theta),dy=Math.cos(theta);
 p.layout.forEach((t,i)=>{const x=X(t.x),y=Y(t.y),len=44;
  body+=line(x,y,x+dx*len,y+dy*len,{stroke:'#c6dde6','stroke-width':12,'stroke-linecap':'round',opacity:.5});
  body+=S('circle',{cx:x,cy:y,r:5.4,fill:i===0?C.source:C.target,stroke:'white','stroke-width':2});
  body+=text(x+9,y-9,t.id,{fill:C.ink,'font-size':10});
 });
 body+=text(35,27,'N ↑',{fill:C.muted,'font-size':11});body+=arrow(W-90,48,W-90+dx*35,48+dy*35,C.teal);body+=text(W-90,84,'气流方向',{'text-anchor':'middle','font-size':9});body+=text(W-20,H-5,`${p.n_turbines} 台 / ${p.model}`,{'text-anchor':'end','font-size':10});
 body+=line(35,H-24,35+500/span*240,H-24,{stroke:C.ink,'stroke-width':2});body+=text(35,H-8,'500 m',{'font-size':9});
 $('layout-chart').innerHTML=svg(W,H,body,'风机实际布局与来流方向');$('direction-value').textContent=$('wind-direction').value+'°';
}
function renderBaseline(){
 renderLayout();$('time-boundary').innerHTML=`<div class="time-strip"><span style="flex:${state.D-1}"></span><span style="flex:1"></span><span style="flex:61"></span></div><div class="time-labels"><span>现场训练</span><span>选轮</span><span>9–10 月评测</span></div>`;
 const p=E.physics[state.farm];horizontalBars('physics-chart',[{label:'无尾流基准',v:p.phy_nw_mean_kw,color:'#9fb4c1'},{label:'加入尾流',v:p.phy_wake_mean_kw,color:C.teal},{label:'观测均值',v:p.obs_mean_kw,color:C.ink}],'kW',0);
 $('physics-note').textContent=`${p.year}年物理回放：布局尾流使整场平均功率相对无尾流基准下降${num(100*(1-p.phy_wake_mean_kw/p.phy_nw_mean_kw),1)}%。气象驱动为ERA5，展示物理基准的变化。`;
}
function arrow(x1,y1,x2,y2,color='#9db8c8',dash=false){return line(x1,y1,x2,y2,{stroke:color,'stroke-width':1.8,'marker-end':'url(#arr)',...(dash?{'stroke-dasharray':'5 4'}:{})})}
const defs='<defs><marker id="arr" viewBox="0 0 10 10" refX="8" refY="5" markerWidth="5" markerHeight="5" orient="auto-start-reverse"><path d="M0 0L10 5L0 10" fill="#7c9bab"/></marker></defs>';
function node(x,y,w,h,title,sub,fill='#fff',stroke='#c3d8e4'){return rect(x,y,w,h,{rx:7,fill,stroke})+text(x+w/2,y+h/2-1,title,{'text-anchor':'middle',fill:C.ink,'font-size':13,'font-weight':600})+text(x+w/2,y+h/2+18,sub,{'text-anchor':'middle',fill:'#819caa','font-size':10})}
function renderModel(){
 const recursive=state.route==='recursive',mobile=innerWidth<620;let body=defs;
 if(!mobile){
  body+=node(0,72,135,66,'历史风速偏差','432个10分钟点');
  body+=node(175,32,365,150,'','', '#f6fafc','#b9d1df');
  body+=text(357,57,'Chronos-2 主体',{'text-anchor':'middle','font-size':13,fill:C.ink,'font-weight':600});
  body+=rect(192,75,211,84,{rx:7,fill:'white',stroke:'#c3d8e4'})+text(297,97,'注意力层',{'text-anchor':'middle',fill:C.ink,'font-size':13,'font-weight':600})+text(297,113,'原参数保留',{'text-anchor':'middle','font-size':10});
  ['Q','K','V','O'].forEach((a,i)=>{body+=rect(204+i*47,125,37,20,{rx:4,fill:i===3?'#f9c5b8':'#ffd9cc',stroke:'#e8a992'});body+=text(222.5+i*47,139,a,{'text-anchor':'middle',fill:'#ba523b','font-size':10})});
  body+=node(428,76,94,82,'输出头','保留原结构');body+=arrow(403,110,426,110);body+=arrow(135,106,173,106);
  body+=node(580,73,112,65,'预测偏差','r̂');body+=arrow(540,106,578,106);
  body+=S('circle',{cx:728,cy:106,r:14,fill:'white',stroke:'#acc7d5'});body+=text(728,112,'＋',{'text-anchor':'middle',fill:'#4c798f','font-size':20});body+=arrow(692,106,712,106);
  body+=node(666,3,125,52,'未来天气基准','b');body+=arrow(728,55,728,90);
  body+=node(772,73,148,65,recursive?'逐步天气修正':'直接天气修正',recursive?'前一步修正接入下一步':'结合近期历史与天气','#fff2ed','#e8b7a6');body+=arrow(742,106,770,106);body+=arrow(728,55,845,73,'#aec7d5',true);
  if(recursive)body+=S('path',{d:'M880 138V162H816V140',fill:'none',stroke:'#df8e77','stroke-width':1.5,'marker-end':'url(#arr)'});
  body+=arrow(920,106,958,106);body+=text(990,102,'风速预测',{'text-anchor':'middle',fill:C.source,'font-size':13,'font-weight':600});body+=text(990,122,'v̂',{'text-anchor':'middle',fill:C.source,'font-size':15});
  $('model-diagram').innerHTML=svg(1030,199,body,'历史偏差经过Chronos-2 QKVO LoRA，预测偏差加回天气基准，再经过天气修正');
 }else{
  body+=node(18,5,300,48,'历史风速偏差','432个10分钟点');body+=arrow(168,53,168,72);
  body+=node(18,75,300,100,'Chronos-2','原主体＋QKVO小参数更新','#f9fcfd','#b9d1df');
  ['Q','K','V','O'].forEach((a,i)=>{body+=rect(61+i*53,142,42,21,{rx:4,fill:'#ffd6c9'});body+=text(82+i*53,157,a,{'text-anchor':'middle',fill:'#bb5b43','font-size':11})});body+=arrow(168,175,168,197);
  body+=node(18,200,300,57,'预测偏差 ＋ 未来天气基准','还原风速初预测');body+=arrow(168,257,168,277);
  body+=node(18,280,300,62,recursive?'逐步天气修正':'直接天气修正',recursive?'上一步修正参与下一步':'近期观测＋未来天气','#fff2ed','#e8b7a6');
  body+=arrow(168,342,168,363);body+=text(168,389,'未来风速预测',{'text-anchor':'middle',fill:C.source,'font-size':15});
  $('model-diagram').innerHTML=svg(336,410,body,'Chronos-2残差微调与天气修正');
 }
 $('model-route').textContent=inputs[state.route]+'。'+(recursive?'将上一步修正量送入下一步。':'同时计算每个预测时刻的修正量。');
 $('adapter-detail').innerHTML=`<div class="adapter-card"><div><h4>注意力层的低秩更新</h4><p>Q、K、V、O分别是查询、键、值、输出的线性投影。每个投影增加低秩矩阵A和B，学习现场风速偏差；基础模型其余参数保留。</p><div class="formula">W′x = Wx + (α/k) B(Ax)</div></div><div><h4>${recursive?'逐步修正':'直接修正'}的输入</h4><p>输入包括432点历史、基础模型还原后的风速预测，以及${inputs[state.route]}。${recursive?'预测下一点时，额外使用上一步修正结果。':'一次输出整个预测区间的修正。'}</p><p>修正头训练使用时间外推的基础模型预测；目标D内最后一段选轮，报告期独立。</p></div></div>`;
}
const names={truth:'实测风速',nwp:'天气基准',residual:'残差微调',center:'单点直接修正',members:'集合统计修正',grid_summary:'区域均值修正',grid:'完整网格修正',center_field:'单点卷积对照',both:'网格＋集合',recursive:'单点逐步修正'};
const inputs={center:'中心点风速',grid_summary:'中心点＋9×9 平均风速',members:'中心点＋31 条集合预报',grid:'9×9 风场、温度与气压',both:'完整网格＋集合预报',recursive:'中心点风速＋上一步修正'};
const options={center:'单点预报',grid_summary:'区域平均',members:'集合预报',grid:'完整网格',both:'网格与集合',recursive:'单点逐步'};
const available={grid:true,members:true};
function enabled(k){
 return (!['grid','grid_summary','both'].includes(k)||available.grid)&&(!['members','both'].includes(k)||available.members);
}
function configure(){
 available.grid=$('have-grid').checked;available.members=$('have-members').checked;
 state.route=available.members&&state.H===24?'members':available.grid?'grid_summary':available.members?'members':state.H===24?'recursive':'center';
 state.off.clear();render();
}
const control=()=>state.route==='grid'?'center_field':state.route==='center'?'residual':'center';
const sg=(x,n=2)=>(x>0?'+':'')+num(x,n);
const delta=(v,b)=>'RMSE '+(v<=b?'降低 ':'增加 ')+num(Math.abs(100*(1-v/b)),2)+'%';
const pick=()=>E.cases[state.farm];
const row=()=>E.pairs.find(a=>a.target===state.farm&&a.source===source().name);
const keyPlan=()=>[currentKey(),state.route,state.source,state.loss,state.power,available.grid,available.members].join('/');
function explanation(){
 const m=state.route,w=cfg().scores.wind;
 const reason={center:'按每个预报时刻的中心风速直接修正，保留最近观测中的局地变化。',grid_summary:'对 81 个格点和 31 条预报取平均，用区域背景风补充单点风速。',members:'把同次起报的 31 条预报压缩成风速标准差、10% 和 90% 分位数，以及随后 3 小时变化量的标准差。',grid:'卷积层读取东西向与南北向风分量、温度和气压。对照组把中心点天气复制到 81 格，保持卷积结构相同。',both:'给卷积层输入周围 81 格的天气，同时输入集合预报的分位数和标准差。此处比较整套配置与单点方案。',recursive:'先预测完整一天的偏差，再将每一步修正量作为下一步的输入，沿天气变化逐点调整。'};
 return reason[m]+' 相比'+names[control()]+'，风速'+delta(w[m],w[control()])+'。'
}
function renderOptions(){
 const w=cfg().scores.wind,m=state.route,b=control();
 const routes=Object.keys(options).filter(k=>k in w&&enabled(k));
 $('have-grid').onchange=configure;$('have-members').onchange=configure;
 $('route-options').innerHTML=routes.map(k=>'<button data-route="'+k+'" aria-pressed="'+(k===m)+'"><b>'+options[k]+'</b><small>'+num(w[k],3)+' m/s</small></button>').join('');
 document.querySelector('.field-panel').hidden=!available.grid;
 $('available-note').textContent=available.grid?(available.members?'可对比区域平均、集合统计和空间编码。':'当前使用各格点的平均天气，保留区域平均与空间编码。'):available.members?'集合风速范围反映天气变化的不确定性。':'仅使用中心点天气。24 小时可把前一步的修正带入下一步。';
 document.querySelectorAll('[data-route]').forEach(e=>e.onclick=()=>{state.route=e.dataset.route;state.off.clear();render()});
 $('plan-name').textContent=names[m];$('plan-note').textContent=explanation();
 $('rail-route').textContent=options[m];$('rail-metric').textContent=num(w[m],3)+' m/s';
 $('route-select').innerHTML=routes.map(k=>'<option value="'+k+'" '+(k===m?'selected':'')+'>'+options[k]+'</option>').join('');
 $('route-select').onchange=e=>{state.route=e.target.value;state.off.clear();render()};
 $('power-available').checked=state.power;
 $('power-view').hidden=!state.power;$('power-empty').hidden=state.power;
 $('power-result').hidden=!state.power;
 $('power-hint').textContent=state.power?'用现场配对数据拟合逐机功率曲线，输出风速与整场功率。':'输出逐机风速。增加同期功率记录后可拟合功率曲线。';
 $('power-option').textContent=state.power?'风速与功率':'仅风速';
 $('compare-brief').innerHTML='<span>'+names[b]+'<b>'+num(w[b],3)+'</b></span><span>→</span><span>'+names[m]+'<b>'+num(w[m],3)+'</b></span><small>风速 RMSE · m/s</small>';
 drawField();
}
function drawField(){
 const a=E.snap[state.farm].find(v=>v.day===state.day&&v.h===state.H),F=a.features;
 const vals=a.field.flat(),lo=Math.min(...vals),hi=Math.max(...vals);
 let b='';
 vals.forEach((v,k)=>{const x=4+(k%9)*32,y=4+Math.floor(k/9)*32,r=(v-lo)/(hi-lo);
 b+=rect(x,y,31,31,{fill:'hsl('+(179+24*r)+' 48% '+(95-63*r)+'%)',rx:2});
 b+=text(x+15.5,y+19,num(v,1),{'text-anchor':'middle','font-size':10,fill:r>.62?'white':C.ink});
 });
 b+=rect(132,132,31,31,{stroke:C.source,'stroke-width':3,fill:'none'});
 $('weather-field').innerHTML=svg(295,295,b,'9×9 格点平均风速，北侧在上');
 $('field-date').textContent=a.valid.slice(5,16)+' UTC';
 $('field-note').innerHTML='<b>'+a.origin.slice(5,16)+' 起报 · 第 '+state.H+' 小时</b><p>取 '+a.init.slice(5,16)+' 起报的天气预报，按 3 小时间隔对齐。橙框为中心点，北侧朝上。</p><dl>'+[['中心点平均风速',F[0]],['区域平均风速',F[4]],['预报风速标准差',F[1]],['3 小时变化量标准差',F[11]]].slice(0,available.members?4:2).map(([k,v])=>'<div><dt>'+k+'</dt><dd>'+num(v,2)+' m/s</dd></div>').join('')+'</dl>';
 document.querySelectorAll('[data-day]').forEach(e=>{e.classList.toggle('active',Number(e.dataset.day)===state.day);e.onclick=()=>{state.day=Number(e.dataset.day);drawField()}});
}
function sourceResult(){
 const p=row(),w=E.pairs.filter(x=>x.target===state.farm).sort((a,b)=>b.gain-a.gain)[0];
 $('source-explanation').textContent='迁入 '+state.farm+' 后，风速 RMSE 平均'+(p.gain>0?'下降':'增加')+num(Math.abs(p.gain))+'%。按迁移实测排序，'+w.source+' 的平均降幅最大，为 '+num(w.gain)+'%。';
 $('source-gain').innerHTML='<div><span>风况差异分数</span><strong>'+num(p.climate)+'</strong><small>越小越相近</small></div><div><span>迁移后误差降幅</span><strong style="color:'+(p.gain>=0?C.teal:C.source)+'">'+sg(p.gain)+'%</strong><small>'+p.n+' 次训练 · 标准差 '+num(p.sd)+' 个百分点</small></div>';
 $('source-scores').textContent='场均风速 · 30 天适配 · 24 h 预测　仅目标场 '+num(p.target_only,3)+' → 迁移后 '+num(p.source_init,3)+' m/s';
 $('syn-title').textContent='合成预训练 · P 场 30 天';
 horizontalBars('synth-chart',[['只用现场数据',2.693],['平滑序列',2.605],['加入 25% 实测变化',2.523],['加入 50% 实测变化',2.678],['全部用实测变化',2.683]].map(([label,v],i)=>({label,v,color:i===2?C.teal:'#a6b9c4'})),'m/s',3);
}
function renderForecast(){
 const q=cfg(),m=state.route,base=control(),s=q.series,wide=innerWidth>650,all=[...new Set(['truth','nwp','residual',base,m])];
 const colors={nwp:'#94a9b5',residual:'#7291b2',[base]:'#178f9c',[m]:'#ed5434',truth:'#17374c'};
 const W=wide?1090:470,H=wide?316:370,L=40,R=15,T=33,B=34,vals=all.flatMap(k=>s[k]),lo=Math.floor(Math.min(...vals)),hi=Math.ceil(Math.max(...vals)),X=i=>L+(i+1)/432*(W-L-R),Y=y=>H-B-(y-lo)/(hi-lo)*(H-T-B);
 const date=d=>new Date(Date.parse(pick().date)+d*86400000).toISOString().slice(5,10);
 let body='',xx=Array.from({length:432},(_,i)=>i);
 for(let j=0;j<3;j++){
  let x=X(j*144-1),width=(W-L-R)/3;
  body+=rect(x,T,width,H-T-B,{fill:j===1?'#edf5f6':'#f8fafc'});
  body+=text(x+width/2,18,date(j),{'text-anchor':'middle',fill:C.ink,'font-size':14,'font-weight':600});
  for(let h of wide?[0,6,12,18]:[0,12])body+=text(X(j*144+h*6-1),H-11,String(h).padStart(2,'0')+':00',{'text-anchor':'middle','font-size':12});
 }
 for(let i=0;i<=4;i++){let v=lo+(hi-lo)*i/4;body+=line(L,Y(v),W-R,Y(v),{stroke:'#d8e4e9'});body+=text(L-6,Y(v)+4,num(v,1),{'text-anchor':'end','font-size':12})}
 body+=text(3,18,'m/s',{'font-size':12});
 for(let j=1;j<3;j++)body+=line(X(j*144-1),T,X(j*144-1),H-B,{stroke:'#aabcca','stroke-dasharray':'3 4'});
 for(let k of ['nwp','residual',base,'truth',m].filter((v,i,a)=>i===a.indexOf(v))){
  if(state.off.has(k))continue;
  let d='';
  if(k==='truth')d=path(xx,s[k],X,Y);
  else for(let j=0;j<432;j+=6*state.H){let idx=xx.slice(j,j+6*state.H);d+=path(idx,idx.map(i=>s[k][i]),X,Y)}
  body+=S('path',{d,stroke:colors[k],fill:'none','stroke-width':k===m?2.9:k==='truth'?1.35:1.9,'stroke-linejoin':'round','stroke-dasharray':k==='nwp'?'6 4':'none',opacity:k==='truth'?.83:1,'data-series':k});
 }
 body+=line(L,T,L,H-B,{id:'cross',visibility:'hidden',stroke:C.ink,'stroke-dasharray':'3 3'})+rect(L,T,W-L-R,H-T-B,{id:'hover',fill:'transparent'});
 $('forecast-chart').innerHTML=svg(W,H,body,'连续三天逐机风速预测对照');
 $('forecast-config').textContent=pick().turbine+'　'+state.H+' h × '+72/state.H+' 次起报　每 10 分钟一个点';
 $('forecast-legend').innerHTML=all.map(k=>'<button data-series-toggle="'+k+'" aria-pressed="'+!state.off.has(k)+'" class="'+(state.off.has(k)?'off':'')+'"><i style="background:'+colors[k]+'"></i>'+names[k]+'</button>').join('');
 document.querySelectorAll('[data-series-toggle]').forEach(e=>e.onclick=()=>{const k=e.dataset.seriesToggle;state.off.has(k)?state.off.delete(k):state.off.add(k);renderForecast()});
 $('forecast-caption').textContent='UTC 时间。选取观测连续、小时均值起伏明显的三天。每隔 '+state.H+' 小时重新起报，分段画出完整预测。下列误差按 9–10 月全部评测窗口计算。';
 $('forecast-metrics').innerHTML=['nwp',base,m].map(k=>'<div style="border-color:'+colors[k]+'">'+names[k]+'<b>'+num(q.scores.wind[k],3)+'</b>m/s</div>').join('');
 $('compare-note').textContent=explanation();
 const area=$('hover'),tip=$('chart-tooltip');
 area.onpointermove=e=>{const r=area.getBoundingClientRect(),i=Math.min(431,Math.max(0,Math.round((e.clientX-r.left)/r.width*432)-1));
 const fmt=j=>new Date(Date.parse(pick().date)+j*600000).toISOString().slice(5,16).replace('T',' ');
 tip.innerHTML='<strong>'+fmt(i+1)+' UTC</strong><br>起报 '+fmt(i-i%(6*state.H))+'<br>'+all.filter(k=>!state.off.has(k)).map(k=>names[k]+'　'+num(s[k][i])+' m/s').join('<br>');
 tip.hidden=false;tip.style.left=Math.max(4,Math.min(innerWidth-246,e.clientX+16))+'px';tip.style.top=Math.max(4,Math.min(innerHeight-230,e.clientY+12))+'px';
 $('cross').setAttribute('visibility','visible');for(let z of ['x1','x2'])$('cross').setAttribute(z,X(i))};
 area.onpointerleave=()=>{tip.hidden=true;$('cross').setAttribute('visibility','hidden')};
}
function summaryV3(){
 const s=cfg().scores,m=state.route,base=control(),g=100*(1-s.wind[m]/s.wind.nwp);
 $('result-title').textContent=names[m]+' · '+state.H+' h';
 $('result-evidence').textContent='9–10 月共同窗口　风速 '+num(s.wind_points,0)+' 点'+(state.power?'　整场功率 '+num(s.power_points,0)+' 点':'');
 $('result-gain').innerHTML='<strong>'+num(g,1)+'%</strong><small>相对天气基准的风速 RMSE 降幅</small>';
 const ks=[...new Set(['nwp','residual',base,m])];
 for(let k of ['wind','power'])horizontalBars('result-'+k+'-chart',ks.map(l=>({label:names[l],v:s[k][l],color:l===m?C.source:l===base?C.teal:'#abc0cc'})),'',k==='wind'?3:0);
 $('transfer-summary').innerHTML=E.season.filter(r=>r.farm===state.farm&&r.D===state.D&&r.H===state.H).map(r=>'<div><b>'+(r.season==='夏'?'春 → 夏':'夏 → 秋')+'</b><table><tr><th>权重来源</th><th>风速 m/s</th>'+(state.power?'<th>功率 kW</th>':'')+'</tr>'+['cold','zero','adapt'].map((k,i)=>'<tr><td>'+['仅当季','前季直接用','前季再微调'][i]+'</td><td>'+num(r['wind_'+k],3)+'</td>'+(state.power?'<td>'+num(r['power_'+k],0)+'</td>':'')+'</tr>').join('')+'</table></div>').join('');
}
function draftTexts(){
 const q=cfg(),p=E.params[state.farm],s=source(),m=state.route,w=q.scores.wind;
 return [state.farm+'，'+p.n_turbines+' 台 '+p.model+'。备选源场 '+s.name+' 的风况差异为 '+num(s.difference)+'，独立跨场对照中 RMSE 降幅为 '+sg(row().gain)+'%。合成预训练参考 P 场 75% 平滑序列与 25% 实测变化片段的配比。',
 '现场 '+state.D+' 天，含训练和选轮。逐机 10 分钟风速，GEFS 起报后 7 小时可用。已有天气输入为'+inputs[m]+'。'+$('power-hint').textContent,
 'Chronos-2 以 432 点风速偏差作历史，QKVO LoRA 微调。未来偏差加回天气基准，预测 '+state.H+' 小时。'+explanation(),
 state.power?'逐机按 0.5 m/s 分箱取功率中位数，线性插值，额定上限 2050 kW。各机组换算后相加。'+(state.loss==='joint'?'功率回传列作独立实验对照。':'风速损失训练。'):'本次只生成逐机风速。',
 '两场共同训练，2023 年 9–10 月实测。天气基准 '+num(w.nwp,3)+'，'+names[m]+' '+num(w[m],3)+' m/s。'+(state.power?'整场功率 RMSE '+num(q.scores.power[m],1)+' kW。':'')+'同场夏季训练管线耗时参考 '+num(E.costs[currentKey()].total_hours,2)+' GPU 小时。']
}

function interpolate(curve,v){const clip=p=>Math.max(0,Math.min(2050,p));if(v<=curve.x[0])return clip(curve.y[0]);let j=curve.x.findIndex(x=>x>=v);if(j<0)return clip(curve.y.at(-1));const i=Math.max(0,j-1),t=(v-curve.x[i])/(curve.x[j]-curve.x[i]||1);return clip(curve.y[i]*(1-t)+curve.y[j]*t)}
function renderPower(){
 const q=cfg(),c=q.curve,W=540,H=305,L=52,R=15,T=13,B=35,maxV=17,maxP=2200,X=x=>L+x/maxV*(W-L-R),Y=y=>H-B-y/maxP*(H-T-B),speed=Number($('curve-speed').value);
 let body='';for(let y of [0,500,1000,1500,2000]){body+=line(L,Y(y),W-R,Y(y));body+=text(L-7,Y(y)+4,y,{'text-anchor':'end','font-size':10})}for(let x of [0,4,8,12,16])body+=text(X(x),H-12,x,{'text-anchor':'middle','font-size':10});
 body+=text(L,T-2,'kW',{'font-size':10});body+=text(W-R,H-12,'m/s',{'text-anchor':'end','font-size':10});
 c.pairs.forEach(([v,p])=>{if(v<=maxV&&p>=0&&p<=maxP)body+=S('circle',{cx:X(v),cy:Y(p),r:1.8,fill:'#94adbd','fill-opacity':.25})});
 const curveX=Array.from({length:171},(_,i)=>i/10).filter(x=>x>=c.x[0]&&x<=Math.min(maxV,c.x.at(-1)));
 body+=S('path',{d:path(curveX,curveX.map(x=>interpolate(c,x)),X,Y),fill:'none',stroke:C.source,'stroke-width':2.7,'data-series':'curve'});
 const pv=interpolate(c,speed);body+=line(X(speed),Y(0),X(speed),Y(pv),{stroke:'#e6a08b','stroke-dasharray':'4 4'});body+=S('circle',{cx:X(speed),cy:Y(pv),r:5,fill:C.source,stroke:'white','stroke-width':2});
 $('power-chart').innerHTML=svg(W,H,body,'真实训练配对与0.5米每秒分箱中位数功率曲线');
 $('power-turbine').textContent=E.cases[state.farm].turbine;
 $('power-note').textContent=`D${state.D}内、选轮之前拟合：${c.fit_start.slice(0,10)} 至 ${c.fit_end_exclusive.slice(0,16)}（UTC，不含截止）。${c.n_pairs}个有效配对，图中按时间等距展示${c.pairs.length}点。`;
 const change=interpolate(c,speed+.5)-pv;
 $('curve-readout').innerHTML=`<strong>${num(speed,1)}</strong> m/s → <strong>${num(pv,0)}</strong> kW <span class="fine">／ 再增加0.5 m/s，约增加 ${num(change,0)} kW</span>`;
 renderGradient();
}
function renderGradient(){
 const joint=state.loss==='joint',mobile=innerWidth<620,W=1020,H=135;let body=defs;
 body+=node(5,18,178,59,'风速模型','QKVO LoRA');body+=node(249,18,158,59,'预测风速','还原后的 v̂');body+=node(473,18,172,59,joint?'可微功率曲线':'现场功率曲线',joint?'单调平滑曲线 f(v̂)':'固定映射 f(v̂)');body+=node(711,18,180,59,'预测功率','与观测功率比较');
 body+=arrow(183,47,247,47)+arrow(407,47,471,47)+arrow(645,47,709,47);
 if(joint){body+=S('path',{d:'M800 79V109H94V79',stroke:C.source,'stroke-width':2,fill:'none','stroke-dasharray':'5 4','marker-end':'url(#arr)'});body+=text(460,101,'功率误差经曲线传回模型',{'text-anchor':'middle',fill:C.source,'font-size':12})}
 else body+=text(510,111,'风速模型学习风速误差，功率曲线用于训练之后的换算',{'text-anchor':'middle','font-size':11});
 if(mobile){body=defs;['风速模型','预测风速',joint?'可微功率曲线':'现场功率曲线','预测功率'].forEach((title,i)=>{body+=node(45,5+i*83,235,58,title,['QKVO LoRA','还原后的 v̂','固定映射 f(v̂)','与观测功率比较'][i]);if(i<3)body+=arrow(162,63+i*83,162,86+i*83)});if(joint)body+=S('path',{d:'M282 286H313V33H282',fill:'none',stroke:C.source,'stroke-width':2,'stroke-dasharray':'4 4','marker-end':'url(#arr)'});$('gradient-diagram').innerHTML=svg(330,325,body,'功率映射及监督路径')}
 else $('gradient-diagram').innerHTML=svg(W,H,body,joint?'功率损失经过可微曲线回传QKVO LoRA':'仅用风速损失更新模型');
 document.querySelectorAll('[data-loss]').forEach(b=>b.classList.toggle('active',b.dataset.loss===state.loss));
 $('joint-formula').innerHTML=joint?'L = L<sub>风速</sub> + λ · mean<sub>有效点</sub> [ (f(v̂) − P) / 2050 ]² <small>λ = 1，P单位kW</small>':'L = L<sub>风速</sub> &emsp; P̂ = f(v̂)';
 const rows=E.power_study.filter(r=>r.farm===state.farm&&r.D===state.D&&r.H===state.H),before=rows.find(r=>r.method==='curve_only'),after=rows.find(r=>r.method==='curve_power_backprop');
 const delta=after.rmse-before.rmse;
 $('power-study').innerHTML=`<span>功率回传专项实测对照</span><span>不回传 <b>${num(before.rmse,1)}</b> kW</span><span>回传 <b>${num(after.rmse,1)}</b> kW</span><span>RMSE ${delta>0?'增加':'减少'} ${num(Math.abs(delta),2)} kW</span>`;
}
function renderResults(){summaryV3();
 const c=E.costs[currentKey()],max=Math.max(c.prefix_hours,c.final_hours,c.other_hours);
 $('cost-reference').innerHTML=`<div class="cost-number">${num(c.total_hours,2)} <small>GPU小时</small></div><div class="cost-bars">`+[['前段微调',c.prefix_hours],['最终微调',c.final_hours],['修正／推理／准备',c.other_hours]].map(([t,v])=>`<div><span>${t}</span><i style="width:${v/max*100}%"></i><b>${num(v,2)}</b></div>`).join('')+'</div>';
 const decisions=[['初始化方案','当季微调','同场前季','跨场验证','合成预训练'],['合成序列中动态片段比例','0%','25%','50%','100%'],['功率监督','仅风速','联合监督']];
 $('decisions').innerHTML=decisions.slice(0,state.power?3:2).map(([k,...values],i)=>'<div class="decision-row"><span>'+k+'</span><select aria-label="'+k+'" data-decision="'+i+'">'+['待决定',...values].map(v=>'<option '+(state.decisions[i]===v?'selected':'')+'>'+v+'</option>').join('')+'</select></div>').join('');
 document.querySelectorAll('[data-decision]').forEach(e=>e.onchange=()=>state.decisions[e.dataset.decision]=e.value);
}
function renderDraft(reset=false){
 const key=keyPlan(),defaults=draftTexts(),saved=reset?null:state.edits[key];
 $('draft-context').textContent=`${state.farm} / ${state.D}天 / ${state.H}h`;
 const titles=['源场与合成','数据与预测基准','模型适配与天气修正','功率拟合','效果参照与专家选择'];
 $('draft-sections').innerHTML=titles.map((t,i)=>`<label><b>${i+1} · ${t}</b><textarea id="plan${i+1}" aria-label="${t}">${esc(saved?saved[i]:defaults[i])}</textarea></label>`).join('');
 document.querySelectorAll('#draft-sections textarea').forEach(el=>el.oninput=()=>{state.edits[key]=[1,2,3,4,5].map(n=>$('plan'+n).value)});
 if(reset)delete state.edits[key];$('saved').textContent='';
}
function openDraft(){renderDraft();$('draft-drawer').hidden=false;$('draft-scrim').hidden=false;$('close-draft').focus()}
function closeDraft(){$('draft-drawer').hidden=true;$('draft-scrim').hidden=true;$('open-draft').focus()}
function exportDraft(){
 const sections=Object.fromEntries([1,2,3,4,5].map(n=>['step'+n,$('plan'+n).value]));
 const output={target:state.farm,days:state.D,horizon:state.H,sections,decisions:state.decisions,
   available:{...available,power:state.power},candidate:row(),evidence:{forecastDate:pick().date,report:'2023-09/10',wind:Object.fromEntries(Object.entries(cfg().scores.wind).filter(([k])=>enabled(k))),power:state.power?Object.fromEntries(Object.entries(cfg().scores.power).filter(([k])=>enabled(k))):null,baseline:control(),selected:state.route,sources:E.provenance},
   implementation:{model:'Chronos-2',adaptation:'QKVO LoRA',historyPoints:432,weatherReleaseLagHours:7,correction:state.route,powerMapping:state.power?'0.5 m/s bin median + linear interpolation':null},version:E.version};
 const url=URL.createObjectURL(new Blob([JSON.stringify(output,null,2)],{type:'application/json'})),a=document.createElement('a');a.href=url;a.download=`${state.farm}_D${state.D}_H${state.H}_plan.json`;a.click();setTimeout(()=>URL.revokeObjectURL(url),1000);$('saved').textContent='当前配置、专家修改和证据来源已导出。';
}
function render(){renderHeader();renderSource();renderOptions();renderBaseline();renderModel();renderForecast();renderPower();renderResults();if(!$('draft-drawer').hidden)renderDraft();showStep(state.step,false)}
document.querySelectorAll('[data-case]').forEach(b=>b.onclick=()=>{state.farm=b.dataset.case;state.source=null;render()});
$('days').onchange=()=>{state.D=Number($('days').value);render()};$('horizon').onchange=()=>{state.H=Number($('horizon').value);if(state.H!==24&&state.route==='recursive')state.route='center';state.off.clear();render()};
document.querySelectorAll('[data-step]').forEach(b=>b.onclick=()=>showStep(b.dataset.step));
document.querySelectorAll('[data-next]').forEach(b=>b.onclick=()=>showStep(b.dataset.next));
$('power-available').onchange=e=>{state.power=e.target.checked;if(!state.power){state.loss='wind';delete state.decisions[2]}render()};
document.querySelectorAll('[data-loss]').forEach(b=>b.onclick=()=>{state.loss=b.dataset.loss;renderGradient()});
$('wind-direction').oninput=renderLayout;$('curve-speed').oninput=renderPower;
$('open-draft').onclick=openDraft;$('review-draft').onclick=openDraft;$('close-draft').onclick=closeDraft;$('draft-scrim').onclick=closeDraft;$('export').onclick=exportDraft;$('reset-draft').onclick=()=>renderDraft(true);
document.addEventListener('keydown',e=>{if(e.key==='Escape'&&!$('draft-drawer').hidden)closeDraft()});
let sizeTimer;window.addEventListener('resize',()=>{clearTimeout(sizeTimer);sizeTimer=setTimeout(()=>{renderModel();renderForecast();renderGradient()},150)});
render();

import fs from 'node:fs/promises';
import path from 'node:path';
import {fileURLToPath} from 'node:url';
import {Workbook,SpreadsheetFile} from '@oai/artifact-tool';

const here=path.dirname(fileURLToPath(import.meta.url));
const residual=process.argv.includes('--residual');
const out=path.join(path.dirname(here),residual?'outputs/physical_residual_seasonal_v1':'outputs/physical_reference_seasonal_v1');
const data=JSON.parse(await fs.readFile(path.join(out,'report_data.json'),'utf8'));
if(data.complete_M_plus_S!==false || data.residual_prediction!==residual)throw new Error('Unexpected experiment');
const wb=Workbook.create();
for(const metric of ['MAE','RMSE']){
  const sh=wb.worksheets.add(metric+'对照');sh.showGridLines=false;
  const widths=[150,180,130,130,130,130,130,150];
  for(let c=0;c<8;c++)sh.getRange(`${'ABCDEFGH'[c]}1:${'ABCDEFGH'[c]}25`).format.columnWidthPx=widths[c];
  sh.getRange('A1:H25').format.font={name:'Microsoft YaHei',size:11,color:'#263B4C'};
  sh.getRange('A1:H1').format.rowHeight=12;
  sh.getRange('A2').values=[[`${residual?'残差组的':'加入参考功率后的'}${metric==='MAE'?'平均绝对误差（MAE）':'均方根误差（RMSE）'}`]];
  sh.getRange('A2').format.font={name:'Microsoft YaHei',size:17,bold:true,color:'#203A55'};
  sh.getRange('A2:H2').format.rowHeight=32;
  sh.getRange('A3').values=[[residual?'气象输入和参考功率与直接组相同，历史目标改为残差，预测后加回参考功率。六模型均未微调。':'保留原M全部输入，只追加参考功率序列。六个模型均未微调，仍直接预测实际功率。']];
  sh.getRange('A4').values=[['Kelmarsh 6台、Penmanshiel 14台。2023年2／5／8／11月8日各24次起报，逐机评分后场内等权平均。']];
  sh.getRange('A3:H4').format.rowHeight=25;
  sh.getRange('A3:A4').format.font={name:'Microsoft YaHei',size:11,color:'#536A7A'};
  const label=residual?'残差组':'新组';
  const headers=['风场','模型',`${residual?'直接组':'原M'}：7天\n误差（kW）`,`${label}：1天\n误差（kW）`,`${label}：2天\n误差（kW）`,`${label}：3天\n误差（kW）`,`${label}：7天\n误差（kW）`,'7天误差降低'];
  const rows=data.matrices[metric];
  if(rows.length!==12)throw new Error('Expected six models and both farms');
  sh.getRange('A6:H18').values=[headers,...rows.map(r=>[...r,null])];
  const table=sh.tables.add('A6:H18',true,'Reference'+metric);table.style='TableStyleMedium2';table.showFilterButton=true;
  sh.getRange('A6:H6').format={fill:'#203A55',font:{name:'Microsoft YaHei',size:11,bold:true,color:'#FFFFFF'},rowHeight:43,wrapText:true,verticalAlignment:'center',horizontalAlignment:'center'};
  sh.getRange('A7:H18').format.rowHeight=31;
  sh.getRange('A7:H18').format.verticalAlignment='center';
  sh.getRange('C7:G18').setNumberFormat('0.00');sh.getRange('C7:H18').format.horizontalAlignment='right';
  sh.getRange('H7:H18').formulas=rows.map((_,i)=>[`=IF(C${i+7}=0,"n.a.",1-G${i+7}/C${i+7})`]);
  sh.getRange('H7:H18').setNumberFormat('0.00%');
  for(let i=0;i<12;i++)sh.getRange(`A${i+7}:H${i+7}`).format.fill=i<6?'#FFFFFF':'#F0F4F8';
  sh.getRange('H7:H18').conditionalFormats.add('cellIs',{operator:'lessThan',formula:0,format:{font:{color:'#A33434'}}});
  sh.getRange('H7:H18').conditionalFormats.add('cellIs',{operator:'greaterThan',formula:0,format:{font:{color:'#166A5C'}}});
  const notes=residual?[
    '误差均评价加回后的实际功率。降低比例为正表示优于直接组，为负表示变差，仅比较同为7天输入。',
    '残差可为负，因此关闭原生非负输出选项。残差和最终功率都没有额外裁剪。',
    '气象和Pref逐值不变，历史功率改为残差；残差＋Pref可在浮点精度内还原原始功率历史。',
    '通用曲线及固定风切变，未模拟尾流或限电。四个起报日不代表全年，残差组也不等于完整M＋S。',
    'SCADA暂按原时刻＋10分钟可用，GEFS暂按初始化后6小时可用；这两项时间假设仍待核实。',
  ]:[
    '误差越低越好。降低比例为正表示改善，为负表示变差；同一行的历史天数指模型输入窗口。',
    '参考功率使用原有GEFS均值天气、机型曲线、轮毂高度和密度修正。未叠加到模型最终输出。',
    '额定功率参与参考计算，但其绝对缩放可能被模型归一化消除；直径未独立使用，不称完整M＋S。',
    '通用机型曲线及固定风切变假设，未模拟尾流或限电。四个起报日的结果不代表全年。',
    'SCADA暂按原时刻＋10分钟可用，GEFS暂按初始化后6小时可用；这两项时间假设仍待核实。',
  ];
  sh.getRange('A20:A24').values=notes.map(x=>[x]);
  sh.getRange('A20:H24').format.font={name:'Microsoft YaHei',size:10,color:'#536A7A'};
  sh.getRange('A20:H24').format.rowHeight=24;
}
const formulaChecks=[];
for(const name of ['MAE对照','RMSE对照']){
  const sh=wb.worksheets.getItem(name);
  const baseline=sh.getRange('C7').values[0][0], measured=sh.getRange('G7').values[0][0];
  sh.getRange('G7').values=[[baseline/2]];wb.recalculate();
  if(Math.abs(sh.getRange('H7').values[0][0]-.5)>1e-12)throw new Error('Improvement formula failed to react');
  sh.getRange('C7').values=[[0]];wb.recalculate();
  if(sh.getRange('H7').values[0][0]!=='n.a.')throw new Error('Zero baseline must be unavailable');
  sh.getRange('C7').values=[[baseline]];sh.getRange('G7').values=[[measured]];
  formulaChecks.push({sheet:name,half_error_updates_to_50_percent:true,zero_baseline_updates_to_na:true,original_metrics_restored:true});
}
wb.recalculate();
await fs.writeFile(path.join(out,'workbook_formula_sensitivity.json'),JSON.stringify(formulaChecks,null,2));
const inspections=[];
for(const name of ['MAE对照','RMSE对照']){
  inspections.push((await wb.inspect({kind:'table',range:`${name}!A6:H18`,include:'values,formulas',tableMaxRows:13,tableMaxCols:8,maxChars:15000})).ndjson);
}
inspections.push((await wb.inspect({kind:'match',searchTerm:'#REF!|#DIV/0!|#VALUE!|#NAME\\?|#N/A|#NUM!|#NULL!|#SPILL!|#CALC!',options:{useRegex:true,maxResults:30},summary:'Final formula error scan'})).ndjson);
await fs.writeFile(path.join(out,'workbook_inspection.ndjson'),inspections.join('\n'));
const output=path.join(out,residual?'残差预测_冻结模型对照.xlsx':'加入物理参考功率_冻结模型对照.xlsx');
await(await SpreadsheetFile.exportXlsx(wb)).save(output);
for(const name of ['MAE对照','RMSE对照']){
  const png=await wb.render({sheetName:name,range:'A1:H24',format:'png',scale:1});
  await fs.writeFile(path.join(out,name+'.png'),new Uint8Array(await png.arrayBuffer()));
}
console.log(JSON.stringify({output,sheets:2,rowsPerSheet:12}));

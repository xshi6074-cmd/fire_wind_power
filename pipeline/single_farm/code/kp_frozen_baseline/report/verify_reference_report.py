"""Reconcile exported cells and cached formulas with independently scored CSV."""
import csv
import hashlib
import json
import math
import sys
import zipfile
import xml.etree.ElementTree as E
from pathlib import Path

BASE=Path(__file__).resolve().parents[1]
RESIDUAL='--residual' in sys.argv
OUT=BASE/('outputs/physical_residual_seasonal_v1' if RESIDUAL else 'outputs/physical_reference_seasonal_v1')
FILE=OUT/('残差预测_冻结模型对照.xlsx' if RESIDUAL else '加入物理参考功率_冻结模型对照.xlsx')
source=list(csv.DictReader((OUT/'farm_metrics.csv').open(encoding='utf-8-sig')))
lookup={(r['farm'],r['model'],int(r['history_days'])):r for r in source}
order=['TimesFM-3.0','Timestral-209M','Timestral-123M','Chronos-2','Timestral-28M','Timestral-5M']
ns={'m':'http://schemas.openxmlformats.org/spreadsheetml/2006/main'}
checked=formulas=0
with zipfile.ZipFile(FILE) as z:
    assert z.testzip() is None
    workbook=E.fromstring(z.read('xl/workbook.xml'))
    names=[s.get('name') for s in workbook.findall('m:sheets/m:sheet',ns)]
    assert names==['MAE对照','RMSE对照']
    ss=[''.join(x.itertext()) for x in E.fromstring(z.read('xl/sharedStrings.xml')).findall('m:si',ns)] if 'xl/sharedStrings.xml' in z.namelist() else []
    for i,metric in enumerate(['MAE','RMSE'],1):
        tree=E.fromstring(z.read(f'xl/worksheets/sheet{i}.xml'))
        cells={c.get('r'):c for c in tree.findall('.//m:sheetData/m:row/m:c',ns)}
        def get(address):
            c=cells[address];v=c.find('m:v',ns)
            assert c.get('t')!='e',(address,v.text if v is not None else '')
            if c.get('t')=='s':return ss[int(v.text)]
            if c.get('t')=='inlineStr':return ''.join(c.find('m:is',ns).itertext())
            if c.get('t')=='str':return v.text if v is not None else ''
            return float(v.text) if v is not None and v.text is not None else None
        rownum=7
        for farm in ['Kelmarsh','Penmanshiel']:
            for model in order:
                assert get(f'A{rownum}')==farm and get(f'B{rownum}')==model
                r=lookup[farm,model,7]
                expected=[float(r[('D_' if RESIDUAL else 'M_')+metric])]+[float(lookup[farm,model,d][metric]) for d in [1,2,3,7]]
                for col,value in zip('CDEFG',expected):
                    assert math.isclose(get(f'{col}{rownum}'),value,rel_tol=1e-12,abs_tol=1e-9)
                    checked+=1
                formula=cells[f'H{rownum}'].find('m:f',ns).text
                assert formula==f'IF(C{rownum}=0,"n.a.",1-G{rownum}/C{rownum})'
                assert math.isclose(get(f'H{rownum}'),1-expected[-1]/expected[0],rel_tol=1e-10,abs_tol=1e-12)
                formulas+=1;rownum+=1
        cfs=tree.findall('m:conditionalFormatting',ns)
        assert cfs and all(x.get('sqref')=='H7:H18' for x in cfs)
        assert sum(len(x.findall('m:cfRule',ns)) for x in cfs)==2
verification=json.loads((OUT/'verification.json').read_text(encoding='utf-8'))
assert verification['models_pending']==[] and verification['complete_M_plus_S'] is False
sensitivity=json.loads((OUT/'workbook_formula_sensitivity.json').read_text(encoding='utf-8'))
assert len(sensitivity)==2 and all(x['half_error_updates_to_50_percent'] and x['zero_baseline_updates_to_na'] and x['original_metrics_restored'] for x in sensitivity)
report={'workbook':FILE.name,'sheets':names,'metric_cells_checked':checked,'formula_cells_checked':formulas,
        'zip_integrity':True,'no_error_cells_in_result_ranges':True,'artifact_engine_formula_response_verified':True,
        'native_Excel_engine_checked':False,'sha256':hashlib.sha256(FILE.read_bytes()).hexdigest()}
(OUT/'workbook_verification.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
print(json.dumps(report,ensure_ascii=False))

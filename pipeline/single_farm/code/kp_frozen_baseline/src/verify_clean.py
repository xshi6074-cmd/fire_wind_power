"""Check all cleaned labels against retained raw records and CSV first records."""
import csv
import io
import json
import re
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

def main():
    checks=[]
    for farm,record,expected in [('Kelmarsh','16807551',6),('Penmanshiel','16807304',14)]:
        audits=json.loads((ROOT/f'outputs/cleaning/{farm}_file_audit.json').read_text(encoding='utf-8'))
        assert len(audits) == (6 if farm=='Kelmarsh' else 41), 'Not all published 2023 members processed'
        assert all(a['raw_rows']-a['duplicate_rows']-a['malformed_timestamp_rows']==a['unique_rows'] for a in audits)
        paths=sorted((ROOT/f'data/clean/{farm}').glob('WT*.parquet'))
        assert len(paths)==expected
        for path in paths:
            turbine=int(re.search(r'WT(\d+)',path.name).group(1))
            clean=pd.read_parquet(path)
            assert len(clean)==52560 and clean.index.is_unique and clean.index.is_monotonic_increasing
            assert clean.index.tz is not None
            fragments=[]
            for fragment in (ROOT/f'data/fragments/{farm}').glob('*.parquet'):
                number=int(re.search(rf'{farm}_(\d+)_',fragment.name).group(1))
                if number==turbine:
                    fragments.append(pd.read_parquet(fragment))
            retained=pd.concat(fragments).drop_duplicates('raw_timestamp',keep='first')
            retained['timestamp']=retained.raw_timestamp+pd.Timedelta(minutes=10)
            retained=retained[retained.timestamp.isin(clean.index)].set_index('timestamp')
            aligned=clean.reindex(retained.index)
            assert np.allclose(retained.power_kw,aligned.power_kw,equal_nan=True)
            wind=retained.wind_speed.mask(retained.wind_speed<0)
            assert np.allclose(wind,aligned.wind_speed,equal_nan=True)
            assert aligned.raw_timestamp.eq(retained.raw_timestamp).all()
            checks.append({'farm':farm,'turbine':turbine,'labels_verified':len(retained),
                           'unique_regular_UTC_grid':True,'power_unchanged':True,'wind_matches_rule':True})
        # Independent Python CSV parsing of the first actual data row in every source member.
        for archive_path in (ROOT/f'data/raw/{record}').glob('*2023*.zip'):
            with zipfile.ZipFile(archive_path) as archive:
                for member in archive.namelist():
                    if not Path(member).name.startswith('Turbine_Data_'):
                        continue
                    with archive.open(member) as binary:
                        stream=io.TextIOWrapper(binary,encoding='utf-8-sig',newline=None)
                        header=next(line for line in stream if line.startswith('# Date and time,'))
                        columns=next(csv.reader([header]))
                        raw=next(row for row in csv.reader(stream) if row and row[0].strip())
                    fragment=pd.read_parquet(ROOT/f'data/fragments/{farm}/{Path(member).stem}.parquet')
                    assert pd.Timestamp(raw[0],tz='UTC')==fragment.raw_timestamp.iloc[0]
                    for source,target in [('Wind speed (m/s)','wind_speed'),('Power (kW)','power_kw')]:
                        value=float(raw[columns.index(source)])
                        assert np.isclose(value,fragment[target].iloc[0],equal_nan=True)
    output={'all_passed':True,'turbines':checks,'independent_csv_first_rows':True,
            'target_interpolation':False,'timestamp_shift_minutes':10,
            'timestamp_semantics':'Conservative bin-end availability assumption; requires producer confirmation'}
    (ROOT/'outputs/cleaning/verification.json').write_text(json.dumps(output,indent=2),encoding='utf-8')
    print(json.dumps({'all_passed':True,'turbines_verified':len(checks)},indent=2))

if __name__=='__main__':
    main()

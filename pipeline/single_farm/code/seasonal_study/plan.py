from pathlib import Path
import json
import pandas as pd

ROOT=Path(__file__).resolve().parent
REPORTS={'winter':'2023-02-15','spring':'2023-05-15','summer':'2023-08-15','autumn':'2023-11-15'}
SOURCES={'spring':('2023-03-01','2023-06-01'),'summer':('2023-06-01','2023-09-01')}


def stamp(s):return str(pd.Timestamp(s,tz='UTC'))


def build():
    jobs=[]
    for h in [6,24,144]:
        for season,date in REPORTS.items():
            for days in [14,30]:
                for farm in ['Kelmarsh','Penmanshiel']:
                    end=pd.Timestamp(date,tz='UTC')
                    jobs.append(dict(id=f'{farm}_{season}_D{days}_H{h}_cold',kind='cold',farm=farm,D=days,H=h,
                        fit_start=str(end-pd.Timedelta(days=days)),fit_end=str(end),
                        report_start=str(end),report_end=str(end+pd.Timedelta(days=7)),deps=[]))
    for h in [6,24,144]:
        for src,tgt in [('spring','summer'),('summer','autumn')]:
            for farm in ['Kelmarsh','Penmanshiel']:
                sid=f'{farm}_{src}_FULL_H{h}'
                jobs.append(dict(id=sid,kind='source',farm=farm,H=h,fit_start=stamp(SOURCES[src][0]),
                                 fit_end=stamp(SOURCES[src][1]),deps=[]))
                end=pd.Timestamp(REPORTS[tgt],tz='UTC')
                jobs.append(dict(id=f'{farm}_{src}_to_{tgt}_H{h}_zero',kind='zero',farm=farm,H=h,source=sid,
                                 report_start=str(end),report_end=str(end+pd.Timedelta(days=7)),deps=[sid]))
                for days in [14,30]:
                    jobs.append(dict(id=f'{farm}_{src}_to_{tgt}_D{days}_H{h}_adapt',kind='adapt',farm=farm,D=days,H=h,
                        source=sid,fit_start=str(end-pd.Timedelta(days=days)),fit_end=str(end),
                        report_start=str(end),report_end=str(end+pd.Timedelta(days=7)),deps=[sid]))
    index={j['id']:j for j in jobs};assert len(index)==len(jobs)==96
    for job in jobs:
        if job.get('source'):
            src=index[job['source']]
            assert src['farm']==job['farm']
            boundary=job.get('fit_start',job['report_start'])
            assert pd.Timestamp(src['fit_end'])<=pd.Timestamp(boundary)
        if 'fit_end' in job and 'report_start' in job:
            assert pd.Timestamp(job['fit_end'])<=pd.Timestamp(job['report_start'])
    (ROOT/'plan.json').write_text(json.dumps(jobs,indent=2))
    return jobs


if __name__=='__main__':print('planned',len(build()))

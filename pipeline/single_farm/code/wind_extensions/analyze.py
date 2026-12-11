"""Five-point windows, deterministic matched quiet controls and correction harm.

Uses exported points only; neither event labels nor selected controls are inputs
to inference. Same-origin windows, explicit overlap counts, no significance claim.
"""
from pathlib import Path
import argparse
import json
import numpy as np
import pandas as pd


def windows(points,threshold):
    if points.duplicated(['farm','turbine','origin','lead_idx']).any():
        raise ValueError('duplicate point keys')
    rows=[]
    for (farm,turbine,origin),g in points.groupby(['farm','turbine','origin']):
        g=g.sort_values('lead_idx')
        if g.lead_idx.tolist()!=list(range(len(g))):
            raise ValueError('missing lead; cannot form consistent trajectories')
        y,b,p=g.label.to_numpy(),g.baseline.to_numpy(),g.pred.to_numpy()
        mask=g['mask'].to_numpy(dtype=bool)
        if not np.isfinite(p).all():
            raise ValueError('nonfinite prediction')
        for j in range(2,len(g)-2):
            sl=slice(j-2,j+3)
            if not mask[sl].all():
                continue
            left,right=y[j]-y[j-1],y[j+1]-y[j]
            kind='peak' if left>=threshold and right<=-threshold else 'valley' if left<=-threshold and right>=threshold else 'quiet' if np.max(np.abs(np.diff(y[sl])))<threshold/2 else 'other'
            if kind=='other':
                continue
            sign=-1 if kind=='valley' else 1
            bp=int(np.argmax(sign*b[sl]))-2;pp=int(np.argmax(sign*p[sl]))-2
            rows.append(dict(farm=farm,turbine=turbine,origin=origin,lead_idx=j,kind=kind,
                month=pd.Timestamp(origin).month,speed_bin=int(y[[j-2,j+2]].mean()//2),
                gain_mse=float(np.mean((y[sl]-b[sl])**2-(y[sl]-p[sl])**2)),
                before_center_error=float(b[j]-y[j]),after_center_error=float(p[j]-y[j]),
                before_peak_offset=bp,after_peak_offset=pp,
                new_turn=bool((p[j]-p[j-1]>=threshold and p[j+1]-p[j]<=-threshold) or
                              (p[j]-p[j-1]<=-threshold and p[j+1]-p[j]>=threshold))))
    return pd.DataFrame(rows)


def analyze(points,threshold):
    w=windows(points,threshold)
    if w.empty:
        return w,{'n_windows':0,'matched_pairs':0}
    w=w.reset_index(drop=True);w['matched_control']=-1
    # Match by farm/turbine, month, exact forecast lead, 2 m/s shoulder-speed bin.
    # Deterministic first unused control: does not inspect predicted errors.
    cols=['farm','turbine','month','lead_idx','speed_bin']
    controls={k:list(g.index) for k,g in w[w.kind=='quiet'].groupby(cols,sort=True)}
    for idx,row in w[w.kind!='quiet'].iterrows():
        candidates=controls.get(tuple(row[c] for c in cols),[])
        if candidates:
            w.loc[idx,'matched_control']=candidates.pop(0)
    pairs=w[w.matched_control>=0]
    quiet_ids=pairs.matched_control.astype(int).tolist()
    return w,{'n_windows':len(w),'matched_pairs':len(pairs),
        'event_gain_mse':float(pairs.gain_mse.mean()) if len(pairs) else None,
        'matched_quiet_gain_mse':float(w.loc[quiet_ids].gain_mse.mean()) if quiet_ids else None,
        'matched_quiet_new_turn_rate':float(w.loc[quiet_ids].new_turn.mean()) if quiet_ids else None,
        'note':'windows may overlap across origins; counts are not independent events; unmatched events retained'}


def main():
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--points',required=True);ap.add_argument('--out',required=True)
    ap.add_argument('--threshold',type=float,required=True)
    a=ap.parse_args()
    if a.threshold<=0:
        raise ValueError('positive physical threshold required')
    out=Path(a.out);out.mkdir(parents=True,exist_ok=False)
    w,summary=analyze(pd.read_parquet(a.points),a.threshold)
    w.to_csv(out/'windows.csv',index=False)
    (out/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')


if __name__=='__main__':
    main()

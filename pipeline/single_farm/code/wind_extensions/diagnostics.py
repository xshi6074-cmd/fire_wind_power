import numpy as np


def five_point(y,base,pred,mask,threshold=1.):
    """Same-origin 5-point morphology; no true-event gating in inference.

    Adjacent qualifying centers are counted as windows, not independent events.
    No pooling across forecast origins or turbine identities.
    """
    result={}
    for kind,sign in [('peak',1),('valley',-1),('quiet',0)]:
        gains=[];height=[];timing=[]
        for i in range(len(y)):
            for j in range(2,y.shape[1]-2):
                sl=slice(j-2,j+3)
                if not mask[i,sl].all():
                    continue
                left=y[i,j]-y[i,j-1];right=y[i,j+1]-y[i,j]
                match=(sign*left>=threshold and sign*right<=-threshold) if sign else np.max(np.abs(np.diff(y[i,sl])))<threshold/2
                if not match:
                    continue
                gains.append(float(np.mean((y[i,sl]-base[i,sl])**2-(y[i,sl]-pred[i,sl])**2)))
                if sign:
                    height.append(float(pred[i,j]-y[i,j]))
                    timing.append(int(np.argmax(sign*pred[i,sl]))-2)
        result[kind]={'n':len(gains),'gain_mse':float(np.mean(gains)) if gains else None,
                      'center_bias_ms':float(np.mean(height)) if height else None,
                      'extremum_offset_steps':float(np.mean(timing)) if timing else None}
    return result

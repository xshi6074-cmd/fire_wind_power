"""D-only monotone power curves, with a weak manufacturer-curve prior."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.interpolate import PchipInterpolator
from sklearn.isotonic import IsotonicRegression
import torch

from coldstart.manifest import origin_bounds, SELECT_HOURS
from fm_finetune.data import STATIC, WindowMaker

RATED = 2050.0
PRIOR_COUNT = 20


def fit(days, horizon, reference_path, output):
    output = Path(output)
    if output.exists():
        return json.loads(output.read_text())
    refs = json.loads(Path(reference_path).read_text())['models']
    start, _, last_origin = origin_bounds(days, horizon)
    end = last_origin - pd.Timedelta(hours=SELECT_HOURS)
    maker = WindowMaker('W_DIRECT', 432, 144)
    result = {'fit_start': str(start), 'fit_end_exclusive': str(end),
              'prior_count': PRIOR_COUNT, 'curves': {}}
    for farm, info in STATIC.items():
        ref = refs['MM92' if farm == 'Kelmarsh' else 'MM82']
        cutoff = float(ref['cut_out_ms'])
        x = np.arange(0.25, cutoff, 0.5)
        prior = np.interp(x, ref['wind_speed_ms'], ref['power_kw'], left=0, right=RATED)
        for turbine in info['turbines']:
            data = maker.scada(turbine)
            wind, power = data['wind'], data['power']
            ok = ((data['ns'] >= start.value) & (data['ns'] < end.value)
                  & np.isfinite(wind) & np.isfinite(power)
                  & (wind >= 0) & (wind < cutoff) & (power >= 0) & (power <= RATED))
            indices = np.clip((wind[ok] / 0.5).astype(int), 0, len(x)-1)
            counts = np.bincount(indices, minlength=len(x))
            sums = np.bincount(indices, weights=power[ok], minlength=len(x))
            values = (sums + PRIOR_COUNT * prior) / (counts + PRIOR_COUNT)
            values = IsotonicRegression(y_min=0, y_max=RATED).fit_transform(
                x, values, sample_weight=counts + PRIOR_COUNT)
            knots = np.r_[0.0, x, cutoff]
            values = np.r_[0.0, values, values[-1]]
            spline = PchipInterpolator(knots, values)
            result['curves'][turbine] = {'x': knots.tolist(), 'coefficients': spline.c.tolist(),
                                         'cutout': cutoff, 'n_pairs': int(ok.sum()),
                                         'bin_counts': counts.tolist()}
    output.write_text(json.dumps(result, indent=2))
    return result


def predict(curve, wind):
    """Identical cubic evaluation in Torch, retaining wind gradients."""
    knots = wind.new_tensor(curve['x'])
    coefficients = wind.new_tensor(curve['coefficients'])
    speed = wind.clamp(0, curve['cutout'])
    index = torch.searchsorted(knots, speed.contiguous(), right=True)-1
    index = index.clamp(0, len(curve['x'])-2)
    delta = speed-knots[index]
    value = ((coefficients[0,index]*delta + coefficients[1,index])*delta
             + coefficients[2,index])*delta + coefficients[3,index]
    return torch.where((wind >= 0) & (wind < curve['cutout']),
                       value.clamp(0, RATED), torch.zeros_like(value))

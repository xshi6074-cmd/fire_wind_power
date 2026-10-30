"""Forecast-time interpolation and normalization from the original grid pipeline."""
import numpy as np


def bracket(hours, requested):
    hours, requested = np.asarray(hours, float), np.asarray(requested, float)
    if len(hours) < 2 or not np.all(np.diff(hours) > 0):
        raise ValueError('forecast leads must strictly increase')
    if requested.min() < hours[0] or requested.max() > hours[-1]:
        raise ValueError('forecast extrapolation prohibited')
    hi = np.searchsorted(hours, requested, side='left').clip(1, len(hours) - 1)
    lo = hi - 1
    return lo, hi, (requested - hours[lo]) / (hours[hi] - hours[lo])


def sample_physical(surface, upper, hours, lead_start, stats, mode='full'):
    if lead_start < 6:
        raise ValueError('six-hour publication buffer violated')
    lo, hi, weight = bracket(hours, lead_start + .25 + np.arange(72) / 3)
    output = []
    for kind, values in [('surface', surface), ('upper', upper)]:
        a, b = values[lo], values[hi]
        w = weight.reshape((72,) + (1,) * (values.ndim - 1))
        valid = (np.isfinite(a) | (w == 1)) & (np.isfinite(b) | (w == 0))
        value = np.nan_to_num(a) * (1 - w) + np.nan_to_num(b) * w
        mean, std = np.asarray(stats[kind]['mean']), np.asarray(stats[kind]['std'])
        if (std <= 0).any():
            raise ValueError('invalid training normalization')
        shape = (1,) + mean.shape + (1, 1)
        value = np.where(valid, (value - mean.reshape(shape)) / std.reshape(shape), 0).astype(np.float32)
        missing = (~valid).astype(np.float32)
        if mode == 'center':
            h, width = value.shape[-2:]
            value = np.broadcast_to(value[..., h//2:h//2+1, width//2:width//2+1], value.shape).copy()
            missing = np.broadcast_to(missing[..., h//2:h//2+1, width//2:width//2+1], missing.shape).copy()
        elif mode == 'zero':
            value, missing = np.zeros_like(value), np.zeros_like(missing)
        elif mode != 'full':
            raise ValueError(mode)
        output.append(np.concatenate([value, missing], axis=1))
    return output

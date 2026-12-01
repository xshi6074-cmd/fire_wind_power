"""Point scores copied from the established study scorer; inputs are m/s."""
import numpy as np

MS_PER_KNOT = 1852 / 3600


def score(prediction, truth, mask):
    p = np.asarray(prediction)[mask].astype(float)
    y = np.asarray(truth)[mask].astype(float)
    if not len(y):
        return {'n': 0}
    error = (p - y) / MS_PER_KNOT
    actual, predicted = y >= 8, p >= 8
    tp, fp = int((actual & predicted).sum()), int((~actual & predicted).sum())
    fn, tn = int((actual & ~predicted).sum()), int((~actual & ~predicted).sum())
    return {'n': len(y), 'actual_strong': int(actual.sum()),
            'mse': float(np.mean(error ** 2)), 'rmse': float(np.sqrt(np.mean(error ** 2))),
            'mae': float(np.mean(abs(error))), 'bias': float(error.mean()),
            'tp': tp, 'fp': fp, 'fn': fn, 'tn': tn, 'accuracy': (tp + tn) / len(y),
            'recall': tp / (tp + fn) if tp + fn else None,
            'precision': tp / (tp + fp) if tp + fp else None,
            'f2': 5 * tp / (5 * tp + 4 * fn + fp) if tp + fp + fn else None}


def publication(prediction, cutoff_knots=None):
    """The current main result uses None; historical studies may request 3 knots."""
    p = np.asarray(prediction)
    return p.copy() if cutoff_knots is None else np.where(p < cutoff_knots * MS_PER_KNOT, 0, p)

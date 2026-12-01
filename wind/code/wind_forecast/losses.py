"""Training objectives; all speeds are m/s and missing labels use a boolean mask."""
import torch
import torch.nn.functional as F


def wind_loss(prediction, target, mask, strong_weight=1.0, strong_cutoff=8.0):
    error = prediction - target
    values = error.square() + strong_weight * (target >= strong_cutoff) * F.relu(-error).square()
    return values[mask].mean() if mask.any() else prediction.sum() * 0


def strong_bce(logits, target, mask, strong_cutoff=8.0):
    if not mask.any():
        return logits.sum() * 0
    return F.binary_cross_entropy_with_logits(logits[mask], (target[mask] >= strong_cutoff).to(logits.dtype))


def vote_objective(fused, target, mask, logits, aggressive_aux, aux_target, aux_mask,
                   strong_weight=1.0, probability_weight=0.1):
    """Natural fused wind + adjacent-valid strong BCE + sampled expert loss."""
    pair = mask[..., 1:] & mask[..., :-1]
    wind = wind_loss(fused, target, mask, strong_weight)
    probability = strong_bce(logits, target[..., 1:], pair)
    auxiliary = wind_loss(aggressive_aux, aux_target, aux_mask, strong_weight)
    return wind + probability_weight * probability + auxiliary

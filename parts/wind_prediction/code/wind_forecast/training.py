"""Reusable optimization steps; caller supplies preprocessed, sampled batches.

The original frozen run used an external cache/queue and a registered selection
split. These functions contain the shared optimization semantics, not that
old scheduling code or a replacement for dataset preparation/epoch selection.
"""
import torch
from .losses import wind_loss, vote_objective
from .model import direct_vote, probabilities72


def wind_step(model, batch, optimizer, probability=None, strong_weight=1.0, clip=1.0):
    model.train()
    optimizer.zero_grad(set_to_none=True)
    raw = model.predict_speed(batch, probability.detach() if probability is not None else None)
    loss = wind_loss(raw, batch['y'], batch['mask'], strong_weight)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
    optimizer.step()
    return float(loss.detach())


def vote_step(conservative, aggressive, feature_provider, probability_head, batch, auxiliary_batch,
              previous, optimizer, train_aggressive=False, probability_weight=0.1, clip=1.0):
    """The BCE probability directly weights two experts; no separate ratio MLP.

    previous must already be standardized using training-only statistics and
    have 71 points. The feature provider and conservative expert stay frozen.
    """
    conservative.eval(); feature_provider.eval()
    aggressive.train(train_aggressive); probability_head.train()
    optimizer.zero_grad(set_to_none=True)
    with torch.no_grad():
        c = conservative.predict_speed(batch)
        features = feature_provider.features(batch)[:, 1:]
    if train_aggressive:
        a = aggressive.predict_speed(batch)
        aux = aggressive.predict_speed(auxiliary_batch)
    else:
        with torch.no_grad():
            a = aggressive.predict_speed(batch)
            aux = aggressive.predict_speed(auxiliary_batch)
    logits = probability_head(features, previous)
    fused = direct_vote(c, a, probabilities72(logits))
    loss = vote_objective(fused, batch['y'], batch['mask'], logits, aux,
                          auxiliary_batch['y'], auxiliary_batch['mask'],
                          probability_weight=probability_weight)
    loss.backward()
    parameters = [p for group in optimizer.param_groups for p in group['params'] if p.requires_grad]
    torch.nn.utils.clip_grad_norm_(parameters, clip)
    optimizer.step()
    return float(loss.detach())

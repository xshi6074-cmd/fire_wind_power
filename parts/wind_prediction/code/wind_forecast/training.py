"""Reusable optimization steps; caller supplies preprocessed, sampled batches.

The original frozen run used an external cache/queue and a registered selection
split. These functions contain the shared optimization semantics, not that
old scheduling code or a replacement for dataset preparation/epoch selection.
"""
import torch
import copy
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


def fit_wind(model, train_loader, validation_loader, optimizer, *, epochs=60, patience=10,
             strong_weight=1.0, clip=1.0):
    """Fit/early-stop the wind model from reusable, caller-prepared batches.

    Each loader must be re-iterable, yield tensor dictionaries on the model's
    device, and keep missing targets marked by mask. An optional probability
    tensor in a batch is treated as frozen input. Sampling and dataset splits
    are controlled by the caller; this function never reads future labels for
    inference or makes filesystem/network requests.
    """
    if epochs < 1 or patience < 1:
        raise ValueError('epochs and patience must be positive')
    best, stale, history, best_state = float('inf'), 0, [], None
    for epoch in range(1, epochs + 1):
        train_total = 0.0; train_points = 0
        for batch in train_loader:
            n = int(batch['mask'].sum())
            if not n:
                continue
            value = wind_step(model, batch, optimizer, batch.get('probability'), strong_weight, clip)
            train_total += value * n; train_points += n
        model.eval(); validation_total = 0.0; validation_points = 0
        with torch.no_grad():
            for batch in validation_loader:
                n = int(batch['mask'].sum())
                if not n:
                    continue
                raw = model.predict_speed(batch, batch.get('probability'))
                value = wind_loss(raw, batch['y'], batch['mask'], strong_weight)
                validation_total += float(value) * n; validation_points += n
        if not train_points or not validation_points:
            raise ValueError('training and validation each need at least one valid target')
        validation_loss = validation_total / validation_points
        history.append({'epoch': epoch, 'train_loss': train_total / train_points,
                        'validation_loss': validation_loss})
        if validation_loss < best - 1e-5:
            best = validation_loss; stale = 0
            best_state = copy.deepcopy(model.state_dict()); best_epoch = epoch
        else:
            stale += 1
        if stale >= patience:
            break
    model.load_state_dict(best_state)
    return {'best_epoch':best_epoch, 'best_validation_loss':best, 'history':history}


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

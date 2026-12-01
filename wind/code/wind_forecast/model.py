"""Original grid/history network and the probability-input / direct-vote variants.

The baseline's module names and tensor operations follow the frozen research
implementation. ``forward`` returns the signed residual; add ``grid_prior`` for
absolute m/s wind speed. The weather sequence is available at forecast origin.
"""
import torch
from torch import nn


class WindNet(nn.Module):
    def __init__(self, n_sites, calendar_dim, dropout=0.05, fusion='mlp', probability_input=False):
        super().__init__()
        if fusion not in {'mlp', 'gru'}:
            raise ValueError('fusion must be mlp or gru')
        self.fusion_kind = fusion
        self.probability_input = probability_input
        w = 32
        self.surface = nn.Sequential(nn.Conv2d(12, 16, 3, padding=1), nn.ReLU(),
                                     nn.Conv2d(16, 32, 3, padding=1), nn.ReLU(),
                                     nn.AdaptiveAvgPool2d((3, 3)), nn.Flatten(), nn.Linear(288, w), nn.ReLU())
        self.upper = nn.Sequential(nn.Conv3d(6, 16, 3, padding=1), nn.ReLU(),
                                   nn.Conv3d(16, 32, 3, padding=1), nn.ReLU(),
                                   nn.AdaptiveAvgPool3d((3, 1, 1)), nn.Flatten(), nn.Linear(96, w), nn.ReLU())
        self.weather_gru = nn.GRU(64, w, batch_first=True, bidirectional=True)
        self.weather_proj = nn.Linear(64, w)
        self.observation = nn.Sequential(nn.Linear(6, w), nn.ReLU())
        self.past_time = nn.Linear(calendar_dim, w)
        self.own_gru = nn.GRU(w, w, batch_first=True)
        self.neighbor_gru = nn.GRU(w, w, batch_first=True)
        self.future_time = nn.Sequential(nn.Linear(calendar_dim, w), nn.ReLU())
        self.station = nn.Embedding(n_sites, 8)
        self.lead = nn.Embedding(72, 8)
        if fusion == 'gru':
            self.fusion = nn.GRU(144, w, batch_first=True)
            self.fusion_proj = nn.Linear(w, 144)
        self.head = nn.Sequential(nn.Linear(145 if probability_input else 144, 64), nn.ReLU(),
                                  nn.Dropout(dropout), nn.Linear(64, 1))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def features(self, batch):
        size, steps = batch['grid_surface'].shape[:2]
        if steps != 72:
            raise ValueError('the registered model expects 72 future points')
        grid = torch.cat([self.surface(batch['grid_surface'].flatten(0, 1)),
                          self.upper(batch['grid_upper'].flatten(0, 1))], -1).reshape(size, steps, 64)
        grid = self.weather_proj(self.weather_gru(grid)[0])
        obs = batch['x'][..., [0, 7, 14]]
        geometry = batch['geometry'][:, None].expand(-1, obs.shape[1], -1, -1)
        obs = self.observation(torch.cat([obs, geometry], -1)) + self.past_time(batch['past_time'])[:, :, None]
        own = self.own_gru(obs[:, :, 0])[1][-1]
        count = obs.shape[2] - 1
        if count < 1:
            raise ValueError('the baseline uses at least one neighbor; use a matched ablation for removal')
        near = self.neighbor_gru(obs[:, :, 1:].permute(0, 2, 1, 3).reshape(size * count, obs.shape[1], 32))[1][-1]
        near = near.reshape(size, count, 32).mean(1)
        combined = torch.cat([own[:, None].expand(-1, steps, -1), near[:, None].expand(-1, steps, -1), grid,
                              self.future_time(batch['future_time']), self.lead.weight[None].expand(size, -1, -1),
                              self.station(batch['ids'][:, 0])[:, None].expand(-1, steps, -1)], -1)
        if self.fusion_kind == 'gru':
            combined = combined + self.fusion_proj(self.fusion(combined)[0])
        return combined

    def forward(self, batch, probability=None):
        features = self.features(batch)
        if self.probability_input:
            if probability is None or probability.shape != features.shape[:2]:
                raise ValueError('probability-input model requires one q per forecast point')
            features = torch.cat([features, probability[..., None]], -1)
        elif probability is not None:
            raise ValueError('this model does not have a probability input')
        return self.head(features)

    def predict_speed(self, batch, probability=None):
        return self(batch, probability)[..., 0] + batch['grid_prior']


def extend_probability_input(base):
    """Append a zero-initialized q column while preserving the baseline output."""
    if base.probability_input:
        raise ValueError('already extended')
    old = base.head[0]
    new = nn.Linear(145, 64, device=old.weight.device, dtype=old.weight.dtype)
    with torch.no_grad():
        new.weight[:, :144].copy_(old.weight)
        new.weight[:, 144].zero_()
        new.bias.copy_(old.bias)
    base.head[0] = new
    base.probability_input = True
    return base


class StrongWindHead(nn.Module):
    """BCE head: 144 features and normalized previous prediction, output 71 logits."""
    def __init__(self, dropout=0.05):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(145, 64), nn.ReLU(), nn.Dropout(dropout), nn.Linear(64, 1))

    def forward(self, features, previous):
        if features.shape[-1] != 144 or features.shape[:-1] != previous.shape:
            raise ValueError('features and previous prediction must align')
        return self.net(torch.cat([features, previous[..., None]], -1))[..., 0]


def probabilities72(logits):
    """Prepend the original experiment's fixed q=0 at the first forecast point."""
    if logits.shape[-1] != 71:
        raise ValueError('expected 71 logits')
    return torch.cat([torch.zeros_like(logits[..., :1]), torch.sigmoid(logits)], dim=-1)


def direct_vote(conservative, aggressive, probability):
    if conservative.shape != aggressive.shape or conservative.shape != probability.shape:
        raise ValueError('expert predictions and probabilities must have the same shape')
    if not torch.isfinite(probability).all() or ((probability < 0) | (probability > 1)).any():
        raise ValueError('probability must be finite and between 0 and 1')
    return (1 - probability) * conservative + probability * aggressive

"""October RA structure, single-point GEFS adaptation ("十月结构的单点GEFS适配版").

Keeps the RA essentials: own/neighbor history GRUs, time/geometry/station/lead
features, concat MLP head, prediction = residual + NWP prior. The surface/upper
grid CNNs of the original are replaced by a per-step single-point weather
encoder (GEFS ensemble mean of 4 vars + real missing flags). This is NOT the
original October model: no spatial grids exist in the current data.
"""
import torch
from torch import nn

FUTURE_STEPS = 144
HIST_STEPS = 288  # 48 h at 10 min


class WindNetSP(nn.Module):
    def __init__(self, n_sites, calendar_dim=4, dropout=0.05):
        super().__init__()
        w = 32
        # single-point weather encoder: [u, v, temp, press] standardized + 4 missing flags
        self.weather = nn.Sequential(nn.Linear(8, w), nn.ReLU())
        # per-station per-step: [wind, missing, age] + geometry(3)
        self.observation = nn.Sequential(nn.Linear(6, w), nn.ReLU())
        self.past_time = nn.Linear(calendar_dim, w)
        self.own_gru = nn.GRU(w, w, batch_first=True)
        self.neighbor_gru = nn.GRU(w, w, batch_first=True)
        self.future_time = nn.Sequential(nn.Linear(calendar_dim, w), nn.ReLU())
        self.station = nn.Embedding(n_sites, 8)
        self.lead = nn.Embedding(FUTURE_STEPS, 8)
        self.head = nn.Sequential(nn.Linear(144, 64), nn.ReLU(),
                                  nn.Dropout(dropout), nn.Linear(64, 1))
        nn.init.zeros_(self.head[-1].weight)
        nn.init.zeros_(self.head[-1].bias)

    def forward(self, batch):
        size = batch["weather"].shape[0]
        steps = batch["weather"].shape[1]
        if steps != FUTURE_STEPS:
            raise ValueError("the adapted model expects 144 future points")
        weather = self.weather(batch["weather"])
        obs = batch["x"]  # [B, 288, S, 3]
        geometry = batch["geometry"][:, None].expand(-1, obs.shape[1], -1, -1)
        obs = self.observation(torch.cat([obs, geometry], -1)) + \
            self.past_time(batch["past_time"])[:, :, None]
        own = self.own_gru(obs[:, :, 0])[1][-1]
        count = obs.shape[2] - 1
        if count < 1:
            raise ValueError("the structure uses at least one neighbor")
        near = self.neighbor_gru(
            obs[:, :, 1:].permute(0, 2, 1, 3).reshape(size * count, obs.shape[1], 32))[1][-1]
        near = near.reshape(size, count, 32).mean(1)
        combined = torch.cat(
            [own[:, None].expand(-1, steps, -1), near[:, None].expand(-1, steps, -1),
             weather, self.future_time(batch["future_time"]),
             self.lead.weight[None].expand(size, -1, -1),
             self.station(batch["ids"][:, 0])[:, None].expand(-1, steps, -1)], -1)
        return self.head(combined)

    def predict_speed(self, batch):
        return self(batch)[..., 0] + batch["grid_prior"]

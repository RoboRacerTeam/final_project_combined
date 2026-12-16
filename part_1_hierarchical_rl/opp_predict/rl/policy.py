"""Network for the decision layer (sb3 features extractor)."""
from __future__ import annotations

import torch
import torch.nn as nn
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor

from . import features as F


class OppAttentionExtractor(BaseFeaturesExtractor):
    def __init__(self, observation_space, d: int = 128, heads: int = 4):
        super().__init__(observation_space, features_dim=3 * d + F.N_ACTIONS)
        self.ego = nn.Sequential(nn.Linear(F.EGO_DIM, d), nn.ReLU(), nn.Linear(d, d), nn.ReLU())
        self.opp = nn.Sequential(nn.Linear(F.OPP_DIM, d), nn.ReLU(), nn.Linear(d, d), nn.ReLU())
        self.empty = nn.Parameter(torch.zeros(1, 1, d))
        self.attn = nn.MultiheadAttention(d, heads, batch_first=True)
        self.norm = nn.LayerNorm(d)

    def forward(self, obs):
        b = obs.shape[0]
        ego = obs[:, :F.EGO_DIM]
        opp = obs[:, F.EGO_DIM:F.EGO_DIM + F.K_OPP * F.OPP_DIM].reshape(b, F.K_OPP, F.OPP_DIM)
        mask = obs[:, -F.N_ACTIONS:]
        present = opp[:, :, 0] > 0.5                                     # (b, K)
        e = self.ego(ego)
        o = self.opp(opp)
        tokens = torch.cat([self.empty.expand(b, 1, -1), o], 1)          # (b, 1 + K, d)
        pad = torch.cat([torch.zeros(b, 1, dtype=torch.bool, device=obs.device), ~present], 1)
        a, _ = self.attn(e[:, None], tokens, tokens, key_padding_mask=pad)
        a = self.norm(a[:, 0] + e)
        o_masked = o.masked_fill(~present[..., None], -1e4)
        m = torch.cat([self.empty.expand(b, 1, -1), o_masked], 1).max(1).values
        return torch.cat([e, a, m, mask], 1)

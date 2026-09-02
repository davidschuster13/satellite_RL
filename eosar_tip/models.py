"""Shared-policy MLP for EO–SAR PPO. No graph-attention (that is the other paper)."""

from __future__ import annotations

import torch
import torch.nn as nn
from ray.rllib.models.modelv2 import ModelV2
from ray.rllib.models.torch.torch_modelv2 import TorchModelV2
from ray.rllib.utils.annotations import override

from .config import FEATURES_PER_SITE, MAX_SATS, MAX_SITES, obs_dim


class FlatMLPModel(TorchModelV2, nn.Module):
    def __init__(self, obs_space, action_space, num_outputs, model_config, name, **kwargs):
        TorchModelV2.__init__(self, obs_space, action_space, num_outputs, model_config, name)
        nn.Module.__init__(self)
        hid = int(model_config.get("custom_model_config", {}).get("hid", 128))
        self.net = nn.Sequential(
            nn.Linear(obs_dim(), hid),
            nn.Tanh(),
            nn.Linear(hid, hid),
            nn.Tanh(),
        )
        self.logits = nn.Linear(hid, num_outputs)
        self.value_head = nn.Linear(hid, 1)
        self._value = None

    @override(TorchModelV2)
    def forward(self, input_dict, state, seq_lens):
        obs = input_dict["obs"].float()
        if obs.dim() == 1:
            obs = obs.unsqueeze(0)
        h = self.net(obs)
        self._value = self.value_head(h).squeeze(-1)
        logits = self.logits(h)
        n_act = logits.shape[-1]
        n_sites = (n_act - 1) // 2
        access = []
        base = MAX_SATS + 5
        for t in range(n_sites):
            access.append(obs[:, base + t * FEATURES_PER_SITE])
        if access:
            acc = torch.stack(access, dim=-1)  # (B, K)
            collect = logits[:, 1 : 1 + n_sites]
            logits[:, 1 : 1 + n_sites] = collect.masked_fill(acc <= 0, -1e9)
        return logits, state

    @override(ModelV2)
    def value_function(self):
        return self._value

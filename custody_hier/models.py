"""RLlib Torch models: masked neighbor attention + hierarchical heads."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
from ray.rllib.models.modelv2 import ModelV2
from ray.rllib.models.torch.torch_modelv2 import TorchModelV2
from ray.rllib.utils.annotations import override

from .config import (
    FEATURES_PER_TARGET,
    MAX_NEIGHBORS,
    MAX_SATS,
    MAX_TARGETS,
    MSG_DIM,
    obs_dim,
)


def _obs_slices():
    p = 0
    id_sl = slice(p, p + MAX_SATS)
    p += MAX_SATS
    self_sl = slice(p, p + 3)
    p += 3
    asg_sl = slice(p, p + MAX_TARGETS + 1)
    p += MAX_TARGETS + 1
    tgt_sl = slice(p, p + MAX_TARGETS * FEATURES_PER_TARGET)
    p += MAX_TARGETS * FEATURES_PER_TARGET
    msg_sl = slice(p, p + MAX_NEIGHBORS * MSG_DIM)
    p += MAX_NEIGHBORS * MSG_DIM
    mask_sl = slice(p, p + MAX_NEIGHBORS)
    return id_sl, self_sl, asg_sl, tgt_sl, msg_sl, mask_sl


class CommGraphHierModel(TorchModelV2, nn.Module):
    """Attention over currently visible ISL neighbors; high-level tip + low-level Δv heads."""

    def __init__(self, obs_space, action_space, num_outputs, model_config, name):
        TorchModelV2.__init__(self, obs_space, action_space, num_outputs, model_config, name)
        nn.Module.__init__(self)
        self._id, self._self, self._asg, self._tgt, self._msg, self._mask = _obs_slices()
        custom = model_config.get("custom_model_config", {}) or {}
        hid = int(custom.get("hid", 128))
        self._attn_mask_fill = float(custom.get("attn_mask_fill", -1.0e9))
        self.enc_self = nn.Sequential(
            nn.Linear(MAX_SATS + 3 + MAX_TARGETS + 1 + MAX_TARGETS * FEATURES_PER_TARGET, hid),
            nn.Tanh(),
        )
        self.enc_msg = nn.Sequential(nn.Linear(MSG_DIM, hid), nn.Tanh())
        self.attn = nn.Linear(hid, 1)
        self.fuse = nn.Sequential(nn.Linear(hid * 2, hid), nn.Tanh(), nn.Linear(hid, hid), nn.Tanh())
        self.logits = nn.Linear(hid, num_outputs)
        self.value_head = nn.Linear(hid, 1)
        self._value = None

    @override(ModelV2)
    def get_initial_state(self):
        return []

    @override(TorchModelV2)
    def forward(self, input_dict, state, seq_lens):
        obs = input_dict["obs"].float()
        if obs.dim() == 1:
            obs = obs.unsqueeze(0)
        self_feat = torch.cat(
            [obs[:, self._id], obs[:, self._self], obs[:, self._asg], obs[:, self._tgt]], dim=-1
        )
        h_self = self.enc_self(self_feat)
        b = obs.shape[0]
        msgs = obs[:, self._msg].reshape(b, MAX_NEIGHBORS, MSG_DIM)
        mask = obs[:, self._mask] > 0  # (b, K)
        h_m = self.enc_msg(msgs)  # (b, K, hid)
        scores = self.attn(h_m).squeeze(-1)  # (b, K)
        scores = scores.masked_fill(~mask, self._attn_mask_fill)
        # if no neighbors, attention mass dumps to a dummy zero message
        empty = ~mask.any(dim=-1, keepdim=True)
        scores = torch.where(empty, torch.zeros_like(scores), scores)
        w = torch.softmax(scores, dim=-1)
        w = torch.where(empty, torch.zeros_like(w), w)
        ctx = (w.unsqueeze(-1) * h_m).sum(dim=1)
        h = self.fuse(torch.cat([h_self, ctx], dim=-1))
        logits = self.logits(h)
        self._value = self.value_head(h).squeeze(-1)
        return logits, state

    @override(ModelV2)
    def value_function(self):
        return self._value


class FlatMLPModel(TorchModelV2, nn.Module):
    """Local-obs MLP used by shared/IPPO baselines (ignores neighbor block)."""

    def __init__(self, obs_space, action_space, num_outputs, model_config, name):
        TorchModelV2.__init__(self, obs_space, action_space, num_outputs, model_config, name)
        nn.Module.__init__(self)
        self._id, self._self, self._asg, self._tgt, _, _ = _obs_slices()
        custom = model_config.get("custom_model_config", {}) or {}
        hid = int(custom.get("hid", 128))
        in_dim = MAX_SATS + 3 + MAX_TARGETS + 1 + MAX_TARGETS * FEATURES_PER_TARGET
        self.net = nn.Sequential(nn.Linear(in_dim, hid), nn.Tanh(), nn.Linear(hid, hid), nn.Tanh())
        self.logits = nn.Linear(hid, num_outputs)
        self.value_head = nn.Linear(hid, 1)
        self._value = None

    @override(TorchModelV2)
    def forward(self, input_dict, state, seq_lens):
        obs = input_dict["obs"].float()
        if obs.dim() == 1:
            obs = obs.unsqueeze(0)
        x = torch.cat([obs[:, self._id], obs[:, self._self], obs[:, self._asg], obs[:, self._tgt]], dim=-1)
        h = self.net(x)
        self._value = self.value_head(h).squeeze(-1)
        return self.logits(h), state

    @override(ModelV2)
    def value_function(self):
        return self._value

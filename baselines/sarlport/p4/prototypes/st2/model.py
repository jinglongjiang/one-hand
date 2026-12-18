"""ST² value network with corrected attention and variable human counts.

Human slots are identity-aligned across all three frames. A false entry in
valid_humans masks that slot in every frame; every batch item needs a human.
"""
import torch
from torch import nn

from third_party.ST2.crowd_nav.policy.ST2 import Attention, Encoder, Embedding


class FixedAttention(Attention):
    def forward(self, x, valid_keys=None):
        q, k, v = map(self.transpose_multihead, self.qkv(x).chunk(3, -1))
        logits = (q @ k.transpose(-2, -1)) * self.scales
        if valid_keys is not None:
            logits = logits.masked_fill(~valid_keys[:, None, None, :], float('-inf'))
        weights = self.attn_dropout(self.softmax(logits))
        z = (weights @ v).permute(0, 2, 1, 3).reshape(x.shape[0], x.shape[1], self.all_head_size)
        return self.proj_dropout(self.out(z))


class SpatialEncoder(Encoder):
    def forward(self, x, valid_keys=None):
        for layer in self.layers:
            x = x + layer.attn(layer.attn_norm(x), valid_keys)
            x = x + layer.mlp(layer.mlp_norm(x))
        return self.encoder_norm(x)


class RepairedST2(nn.Module):
    def __init__(self):
        super().__init__()
        self.embedding = Embedding(13, 128, 0.1)
        self.spatial_encoder = SpatialEncoder(128, 8, 1, 4, 0.1, 0.1)
        self.temporal_encoder = Encoder(128, 8, 1, 4, 0.1, 0.1)
        for encoder in (self.spatial_encoder, self.temporal_encoder):
            for layer in encoder.layers:
                layer.attn = FixedAttention(128, 8, 0.1, 0.1)
        self.value_head = nn.Sequential(nn.Linear(134, 256), nn.GELU(),
                                        nn.Linear(256, 128), nn.GELU(), nn.Linear(128, 1))

    @staticmethod
    def _validate(history, valid_humans):
        if history.ndim != 4 or history.shape[1] != 3 or history.shape[2] < 1 or history.shape[3] != 13:
            raise ValueError('history must have shape [B, 3, N, 13] with N >= 1')
        b, _, n, _ = history.shape
        if valid_humans is None:
            return torch.ones(b, n, dtype=torch.bool, device=history.device)
        if valid_humans.dtype != torch.bool or valid_humans.shape != (b, n) or valid_humans.device != history.device:
            raise ValueError('valid_humans must be a boolean [B, N] tensor on the history device')
        if not valid_humans.any(dim=1).all():
            raise ValueError('each batch item must contain at least one valid human')
        return valid_humans

    def encode_history(self, history, valid_humans=None):
        valid = self._validate(history, valid_humans)
        b, t, n, _ = history.shape
        clean = torch.where(valid[:, None, :, None], history, 0.)
        spatial_mask = valid[:, None, :].expand(b, t, n).reshape(b * t, n)
        spatial = self.spatial_encoder(self.embedding(clean.reshape(b * t, n, 13)), spatial_mask)
        temporal = spatial.reshape(b, t, n, 128).permute(0, 2, 1, 3).reshape(b * n, t, 128)
        tokens = self.temporal_encoder(temporal).reshape(b, n, t, 128).permute(0, 2, 1, 3)
        return torch.where(valid[:, None, :, None], tokens, 0.).reshape(b, t * n, 128)

    def forward(self, history, valid_humans=None):
        valid = self._validate(history, valid_humans)
        tokens = self.encode_history(history, valid)
        pooled = tokens.sum(dim=1) / (valid.sum(dim=1, keepdim=True) * history.shape[1])
        first = valid.to(torch.int64).argmax(dim=1)
        robot = history[torch.arange(history.shape[0], device=history.device), -1, first, :6]
        return self.value_head(torch.cat((pooled, robot), dim=-1)).squeeze(-1)

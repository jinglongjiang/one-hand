"""Future tokens for the time-first, max-pooled KinematicRL encoder."""

import torch
from torch import nn

from .pooling import EncoderPolicy, TimeFirstMaxEncoder


def cv_displacements(humans, dt, horizon, mask=None):
    """Average the last two measured velocities and extrapolate in world coordinates."""
    velocity = humans[:, -2:, :, 2:4].mean(dim=1)
    if mask is not None:
        velocity = torch.where(mask[:, -2, :, None], velocity, humans[:, -1, :, 2:4])
    steps = torch.arange(1, horizon + 1, dtype=humans.dtype, device=humans.device)
    return velocity[:, None] * (steps * dt)[None, :, None, None]


class FutureEncoder(TimeFirstMaxEncoder):
    future = "cv"
    dt = 0.25
    horizon = round(3 / dt)

    def __init__(self, observation_space, **kwargs):
        super().__init__(observation_space, **kwargs)
        if self.future == "learn":
            self.future_head = nn.Linear(self.embedding.out_features, self.horizon * 2)

    def displacement(self, robots, humans, mask=None):
        if self.future == "cv":
            return cv_displacements(humans, self.dt, self.horizon, mask)
        b, n, h, _ = humans.shape
        rp, hp = self.transform_to_polar(robots, humans)
        joint = torch.cat((hp, rp.unsqueeze(-2).expand(-1, -1, h, -1)), dim=-1)
        emb = self.embedding(joint).transpose(1, 2).reshape(b * h, n, -1).contiguous()
        tokens = self.positional_encoding(emb)
        causal = torch.triu(torch.ones(n, n, device=emb.device), diagonal=1).bool()
        if mask is not None:
            valid = mask.transpose(1, 2).reshape(b * h, n)
            causal = (causal | ~valid.unsqueeze(1)) & ~torch.eye(n, dtype=torch.bool, device=emb.device)
            causal = causal.repeat_interleave(self.num_heads, dim=0)
        past = self.temporal_encoder(tokens, attn_mask=causal)[:, -1]
        return self.future_head(past).reshape(b, h, self.horizon, 2).transpose(1, 2)

    def encode_observations(self, robots, humans, mask=None):
        b, n, h, _ = humans.shape
        rp, hp = self.transform_to_polar(robots, humans)
        joint = torch.cat((hp, rp.unsqueeze(-2).expand(-1, -1, h, -1)), dim=-1)
        displacement = self.displacement(robots, humans, mask)
        last = humans[:, -1:]
        future_humans = last.expand(-1, self.horizon, -1, -1).clone()
        future_humans[..., :2] = last[..., :2] + displacement
        initial = torch.zeros_like(displacement[:, :1])
        future_humans[..., 2:4] = torch.diff(torch.cat((initial, displacement), dim=1), dim=1) / self.dt
        future_robots = robots[:, -1:].expand(-1, self.horizon, -1)
        fr, fh = self.transform_to_polar(future_robots, future_humans)
        future_joint = torch.cat((fh, fr.unsqueeze(-2).expand(-1, -1, h, -1)), dim=-1)
        if mask is not None:
            mask = torch.cat((mask, mask[:, -1:].expand(-1, self.horizon, -1)), dim=1)
        return self.time_then_space(self.embedding(torch.cat((joint, future_joint), dim=1)), mask, rp[:, -1])

    def forward_fixed_human(self, raw):
        obs = raw.reshape(raw.shape[0], self.n_past, -1)
        robots = obs[..., :self.raw_robot_state_dims]
        humans = obs[..., self.raw_robot_state_dims:].reshape(raw.shape[0], self.n_past, self.max_human_num, -1)
        return self.encode_observations(robots, humans)


class FutureLearnEncoder(FutureEncoder):
    future = "learn"


class FutureCVPolicy(EncoderPolicy):
    encoder_class = FutureEncoder


class FutureLearnPolicy(EncoderPolicy):
    encoder_class = FutureLearnEncoder

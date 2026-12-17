"""Evaluation-only variable-width adapter for the original KinematicRL encoder."""

import torch
import numpy as np
import gymnasium as gym

from .pooling import masked_max, order_of, pooling_of, repr_of


class VisibleHumanMask(gym.ObservationWrapper):
    """Mark the packed sensor-visible entries, not the total population."""

    def __init__(self, env):
        super().__init__(env)
        self.width = env.unwrapped.max_human_num
        self.observation_space = gym.spaces.Box(-np.inf, np.inf,
                                                shape=(env.observation_space.shape[0] + self.width,),
                                                dtype=np.float32)

    def observation(self, observation):
        seen = int(np.count_nonzero(self.env.unwrapped.sensor_mask[-1]))
        mask = np.zeros(self.width, dtype=np.float32)
        mask[:seen] = 1
        return np.concatenate((observation, mask))


def original_polar(encoder, robot, humans):
    """Restore the W4 mother transform without changing the W7 ablation."""
    if repr_of(encoder) == "ego":  # p4 direction D (pooling.EgoEncoder): its own transform is the whole token
        return encoder.transform_to_polar(robot, humans)
    r, h = encoder.transform_to_polar(robot, humans)
    theta = robot[..., 2]
    r = r.clone()
    h = h.clone()
    r[..., 4] = torch.atan2(torch.sin(theta), torch.cos(theta))
    angle = torch.atan2(humans[..., 3], humans[..., 2]) - theta.unsqueeze(-1)
    h[..., 3] = torch.atan2(torch.sin(angle), torch.cos(angle))
    return r, h


def encode_varying(encoder, raw_obs, max_humans):
    """Encode stacked observations with per-frame visible-person masks.

    A frame is robot(8), padded humans(max_humans*5), then a mask.  The
    zero-visible case skips spatial attention and pools to zero, preserving the
    independently encoded robot state; otherwise attention sees valid keys only.
    """
    b = raw_obs.shape[0]
    n = encoder.n_past
    if raw_obs.shape != (b, n * (8 + 6 * max_humans)):
        raise ValueError("Unexpected stacked observation shape")
    obs = raw_obs.reshape(b, n, -1)
    mask_values = obs[..., -max_humans:]
    if not torch.all((mask_values == 0) | (mask_values == 1)):
        raise ValueError("Human masks must be binary")
    mask = mask_values.bool()
    robots = obs[..., :8]
    humans = obs[..., 8:-max_humans].reshape(b, n, max_humans, 5)
    if hasattr(encoder, "encode_observations"):
        return encoder.encode_observations(robots, humans, mask)
    robot_polar, human_polar = original_polar(encoder, robots, humans)
    joint = torch.cat((human_polar, robot_polar.unsqueeze(-2).expand(-1, -1, max_humans, -1)), dim=-1)
    embedded = encoder.embedding(joint.reshape(b * n, max_humans, -1))
    if pooling_of(encoder) == "group":  # p4 direction G (pooling.GroupLocalEncoder)
        return encoder.group_encode(embedded.reshape(b, n, max_humans, -1), mask, human_polar[..., 0], robot_polar)
    if order_of(encoder) == "ts":  # p4 direction D (pooling.TimeFirstEncoder)
        return encoder.time_then_space(embedded.reshape(b, n, max_humans, -1), mask, robot_polar[:, -1, :], human_polar[:, -1])
    valid = mask.reshape(b * n, max_humans)
    nonempty = valid.any(dim=1)
    pooled = embedded.new_zeros((b * n, embedded.shape[-1]))
    if nonempty.any():
        features = encoder.spatial_encoder(embedded[nonempty], key_padding_mask=~valid[nonempty])
        if pooling_of(encoder) == "max":  # p4 direction D (pooling.MaxPoolEncoder)
            pooled[nonempty] = masked_max(features, valid[nonempty])
        elif pooling_of(encoder) != "mean":  # smax / lse / pma / sgmax (pooling.PooledEncoder)
            pooled[nonempty] = encoder.pool(features, valid[nonempty], robot_polar.reshape(b * n, -1)[nonempty])
        else:
            pooled[nonempty] = (features * valid[nonempty].unsqueeze(-1)).sum(dim=1) / valid[nonempty].sum(dim=1, keepdim=True)
    temporal = encoder.positional_encoding(pooled.reshape(b, n, -1))
    causal = torch.triu(torch.ones((n, n), device=raw_obs.device), diagonal=1).bool()
    temporal = encoder.temporal_encoder(temporal, attn_mask=causal)[:, -1, :]
    return encoder.output_layer(torch.cat((temporal, robot_polar[:, -1, :]), dim=-1))

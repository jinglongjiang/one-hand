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


def keep_nearest(obs, masks, distance, k, width):
    """Test-time truncation: only the k sensor-visible people nearest the robot now stay visible, in every stacked frame.

    obs is one stacked observation (frames of robot, width*5 packed humans, width mask); masks[f] is the population
    sensor mask of stacked frame f (its packed slot s is person flatnonzero(masks[f])[s]); distance is each person's
    current distance to the robot. Every frame is re-packed as the simulator packs a frame where everyone else is
    unseen (kept people in index order, -100 position pad, VisibleHumanMask prefix mask), so a kept person holds the
    same slot across frames whenever the population's visibility does not change. Returns (obs, None) untouched if
    nobody is dropped, else (truncated copy, people kept in the last frame).
    """
    now = np.flatnonzero(masks[-1])
    keep = np.zeros(len(distance), bool)
    keep[now[np.argsort(distance[now], kind="stable")[:k]]] = True
    if all(keep[m].all() for m in masks):
        return obs, None
    frames = obs.reshape(len(masks), -1).copy()
    for f, m in zip(frames, masks):
        people, mask = f[-6 * width:-width].reshape(width, 5), f[-width:]
        kept = people[:np.count_nonzero(m)][keep[m]]
        people[:] = 0
        people[:, :2] = -1e2  # CrowdSim._get_obs_and_mask pad_value
        people[:len(kept)] = kept
        mask[:] = 0
        mask[:len(kept)] = 1
    return frames.reshape(obs.shape), len(kept)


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

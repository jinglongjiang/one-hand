"""Build future displacement labels from training trajectories only."""

import numpy as np
import torch

from .future_data import expert_sequences


def expert_lookup(observations):
    """Index within-episode expert labels by the exact native float32 observation."""
    observations = np.asarray(observations, dtype=np.float32)
    _, displacement, valid = expert_sequences(observations)
    index = {}
    for i, row in enumerate(observations):
        key = row.tobytes()
        if key in index:
            prev = index[key]
            if not (np.array_equal(valid[i], valid[prev]) and np.array_equal(displacement[i], displacement[prev])):
                raise ValueError('Identical expert observation has conflicting future labels')
        else:
            index[key] = i
    return index, displacement.astype(np.float32), valid


def rollout_labels(observations, episode_starts, horizon=12):
    """Return world displacement and mask, never crossing resets or invisible-person frames."""
    obs = np.asarray(observations)
    starts = np.asarray(episode_starts, dtype=bool)
    if obs.ndim != 3 or obs.shape[-1] != 132 or starts.shape != obs.shape[:2] or horizon < 1:
        raise ValueError('Expected a four-frame, five-person vector rollout')
    t, n = starts.shape
    human = obs[..., -25:].reshape(t, n, 5, 5)
    visible = (human[..., 4] > 0).all(axis=-1)
    labels = np.zeros((t, n, horizon, 5, 2), dtype=np.float32)
    mask = np.zeros((t, n, horizon), dtype=bool)
    for start in range(t):
        valid = visible[start].copy()
        for step in range(1, min(horizon, t - start - 1) + 1):
            valid &= ~starts[start + step] & visible[start + step]
            mask[start, :, step - 1] = valid
            labels[start, :, step - 1] = np.where(valid[:, None, None],
                                                  human[start + step, :, :, :2] - human[start, :, :, :2], 0)
    return labels, mask


def auxiliary_loss(encoder, observations, target, mask):
    """Mean squared world displacement in metres, excluding unavailable steps."""
    b = observations.shape[0]
    obs = observations.reshape(b, encoder.n_past, 33)
    robots, humans = obs[..., :8], obs[..., 8:].reshape(b, encoder.n_past, 5, 5)
    prediction = encoder.displacement(robots, humans)
    mask = mask.to(device=prediction.device, dtype=prediction.dtype)
    target = target.to(device=prediction.device, dtype=prediction.dtype)
    if prediction.shape != target.shape or mask.shape != prediction.shape[:2]:
        raise ValueError('Future target or mask shape mismatch')
    return ((prediction - target).square() * mask[..., None, None]).sum() / (mask.sum().clamp(min=1) * 10)

"""Recover within-episode history and future positions from five-person expert observations."""

import numpy as np


def expert_sequences(observations, horizon=12):
    """Return eight-frame history, future displacement and validity for a native expert cache.

    The cache stores successful episodes consecutively, each as overlapping four-frame stacks.
    A reset repeats the first frame four times. Reject ambiguous boundaries or invisible people
    rather than associating different people or episodes.
    """
    obs = np.asarray(observations)
    if obs.ndim != 2 or obs.shape[1] != 132 or not len(obs) or horizon < 1 or not np.isfinite(obs).all():
        raise ValueError("Expected finite nonempty four-frame five-human observations")
    frames = obs.reshape(-1, 4, 33)
    humans = frames[:, -1, 8:].reshape(-1, 5, 5)
    if np.any(humans[:, :, 4] <= 0):
        raise ValueError("Expert people must all be visible to preserve slot identity")
    reset = (frames == frames[:, :1]).all(axis=(1, 2))
    continuity = (frames[:-1, 1:] == frames[1:, :-1]).all(axis=(1, 2))
    if not reset[0] or np.any(reset[1:] == continuity):
        raise ValueError("Expert cache has ambiguous or inconsistent episode boundaries")
    indices = np.arange(len(frames))
    start = np.maximum.accumulate(np.where(reset, indices, 0))
    end = np.minimum.accumulate(np.where(reset, indices, len(frames))[::-1])[::-1]
    end = np.r_[end[1:], len(frames)]
    history_index = np.maximum(indices[:, None] - np.arange(7, -1, -1), start[:, None])
    history = frames[history_index, -1].reshape(-1, 8 * 33)
    future_index = indices[:, None] + np.arange(1, horizon + 1)
    valid = future_index < end[:, None]
    future = humans[np.minimum(future_index, len(humans) - 1), :, :2] - humans[:, None, :, :2]
    return history, np.where(valid[:, :, None, None], future, 0), valid

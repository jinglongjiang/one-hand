import numpy as np
import pytest

from p4.prototypes.kinematic_handoff.future_data import expert_sequences


def observations(episodes):
    rows = []
    for length in episodes:
        initial = np.zeros(33)
        initial[8:] = np.tile([1, 2, 1, 0, .3], 5)
        history = [initial.copy()] * 4
        for t in range(length):
            frame = initial.copy()
            frame[0] = t
            frame[8::5] += t
            history = history[1:] + [frame]
            rows.append(np.concatenate(history))
    return np.array(rows)


def test_reconstruct_without_crossing_episodes():
    data = observations([3, 2])
    history, future, valid = expert_sequences(data, horizon=3)
    assert history.shape == (5, 264)
    assert future.shape == (5, 3, 5, 2)
    assert valid.tolist() == [[True, True, False], [True, False, False],
                              [False, False, False], [True, False, False], [False, False, False]]
    assert np.array_equal(future[0, :2, 0], [[1, 0], [2, 0]])
    assert np.array_equal(history[3].reshape(8, 33), np.tile(data[3, -33:], (8, 1)))


def test_reject_invisible_or_inconsistent_cache():
    data = observations([3, 2])
    data[1, -1] = 0
    with pytest.raises(ValueError):
        expert_sequences(data)

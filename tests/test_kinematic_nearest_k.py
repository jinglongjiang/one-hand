import numpy as np

from p4.prototypes.kinematic_handoff.varying import keep_nearest


def stacked(masks, people, width):
    """Pack frames like CrowdSim + VisibleHumanMask: visible people in index order, -100 position pad, prefix mask."""
    frames = []
    for f, m in enumerate(masks):
        h = np.zeros((width, 5), np.float32)
        h[:, :2] = -1e2
        h[:m.sum()] = people[f][m]
        mask = np.zeros(width, np.float32)
        mask[:m.sum()] = 1
        frames.append(np.concatenate((np.full(8, f, np.float32), h.ravel(), mask)))
    return np.concatenate(frames)


def test_keeps_the_nearest_in_every_frame_with_stable_slots():
    rng = np.random.default_rng(0)
    width, pop = 20, 8
    people = rng.normal(size=(4, pop, 5)).astype(np.float32)
    masks = [np.ones(pop, bool)] * 4
    distance = np.array([5., 1., 7., 2., 2., 9., 3., 0.5])  # nearest five: 7, 1, 3, 4 (tie, index order), 6
    out, kept = keep_nearest(stacked(masks, people, width), masks, distance, 5, width)
    assert kept == 5
    frames = out.reshape(4, -1)
    for f in range(4):
        assert (frames[f, :8] == f).all()
        assert (frames[f, -width:] == [1] * 5 + [0] * 15).all()
        h = frames[f, 8:-width].reshape(width, 5)
        assert (h[:5] == people[f][[1, 3, 4, 6, 7]]).all()  # index order, same slot every frame
        assert (h[5:, :2] == -1e2).all() and (h[5:, 2:] == 0).all()


def test_dropped_from_history_when_not_visible_now():
    width, pop = 20, 4
    people = np.arange(4 * pop * 5, dtype=np.float32).reshape(4, pop, 5)
    masks = [np.ones(pop, bool)] * 3 + [np.array([True, False, True, True])]
    out, kept = keep_nearest(stacked(masks, people, width), masks, np.arange(pop, dtype=float), 3, width)
    assert kept == 3
    frames = out.reshape(4, -1)
    for f in range(4):
        assert (frames[f, 8:8 + 15].reshape(3, 5) == people[f][[0, 2, 3]]).all()
        assert frames[f, -width:].sum() == 3


def test_noop_when_nobody_is_dropped():
    width, pop = 20, 5
    people = np.ones((4, pop, 5), np.float32)
    masks = [np.ones(pop, bool)] * 4
    obs = stacked(masks, people, width)
    out, kept = keep_nearest(obs, masks, np.arange(pop, dtype=float), 5, width)
    assert out is obs and kept is None

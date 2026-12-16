import numpy as np
import torch

from p4.prototypes.kinematic_handoff.future_supervision import rollout_labels, auxiliary_loss
from p4.prototypes.kinematic_handoff.future import FutureLearnPolicy
from test_kinematic_pooling import build, frames


def test_rollout_labels_stop_at_reset_and_invisibility():
    obs = np.zeros((5, 2, 132), dtype=np.float32)
    human = obs[..., -25:].reshape(5, 2, 5, 5)
    human[..., 4] = .3
    for t in range(5):
        human[t, ..., 0] = t
    starts = np.zeros((5, 2), dtype=bool)
    starts[3, 0] = True
    human[2, 1, 2, 4] = 0
    labels, mask = rollout_labels(obs, starts, horizon=3)
    assert mask[0, 0].tolist() == [True, True, False]
    assert mask[0, 1].tolist() == [True, False, False]
    assert labels[0, 0, :, 0, 0].tolist() == [1, 2, 0]
    assert not mask[2, 0].any()


def test_auxiliary_loss_has_gradient_and_decreases():
    encoder = build(FutureLearnPolicy).eval().features_extractor
    fixed, _ = frames()
    target = torch.ones(3, encoder.horizon, 5, 2)
    mask = torch.ones(3, encoder.horizon, dtype=torch.bool)
    optimizer = torch.optim.Adam(encoder.future_head.parameters(), lr=.01)
    values = []
    for _ in range(40):
        optimizer.zero_grad()
        loss = auxiliary_loss(encoder, fixed, target, mask)
        loss.backward()
        assert encoder.future_head.weight.grad is not None
        assert torch.isfinite(encoder.future_head.weight.grad).all()
        optimizer.step()
        values.append(loss.item())
    assert values[-1] < values[0] * .25


def test_evaluation_forward_does_not_access_training_labels(monkeypatch):
    from p4.prototypes.kinematic_handoff import future_training
    def forbidden(*args, **kwargs):
        raise AssertionError('Evaluation accessed future labels')
    monkeypatch.setattr(future_training, 'auxiliary_loss', forbidden)
    policy = build(FutureLearnPolicy).eval()
    fixed, _ = frames()
    with torch.no_grad():
        output = policy(fixed, deterministic=True)
    assert all(torch.isfinite(x).all() for x in output)

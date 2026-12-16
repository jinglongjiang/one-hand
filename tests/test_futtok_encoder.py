import importlib

import torch

from p4.prototypes.kinematic_handoff.future import FutureCVPolicy, FutureLearnPolicy, cv_displacements
from p4.prototypes.kinematic_handoff.pooling import TimeFirstMaxPolicy, use_pooling
from p4.prototypes.kinematic_handoff.varying import encode_varying
from test_kinematic_pooling import build, frames


def test_none_is_original_bitwise():
    use_pooling("max", "ts", future="none")
    cls = importlib.import_module("crowd_nav.algorithms.kinematicrl.kinematicRL").KinematicRLPolicy
    a, b = build(TimeFirstMaxPolicy), build(cls)
    fixed, padded = frames()
    a.eval(); b.eval()
    with torch.no_grad():
        assert all(torch.equal(x, y) for x, y in zip(a(fixed, deterministic=True), b(fixed, deterministic=True)))
        assert torch.equal(encode_varying(a.features_extractor, padded.reshape(3, -1), 20),
                           encode_varying(b.features_extractor, padded.reshape(3, -1), 20))


def test_cv_arithmetic_and_shapes():
    humans = torch.zeros(1, 4, 1, 5)
    humans[0, -2, 0, 2:4] = torch.tensor([1., 2.])
    humans[0, -1, 0, 2:4] = torch.tensor([3., 0.])
    assert torch.equal(cv_displacements(humans, .25, 2)[0, :, 0], torch.tensor([[.5, .25], [1., .5]]))
    fixed, padded = frames()
    for policy in (FutureCVPolicy, FutureLearnPolicy):
        encoder = build(policy).eval().features_extractor
        with torch.no_grad():
            assert encoder(fixed).shape == (3, encoder.features_dim)
            assert encode_varying(encoder, padded.reshape(3, -1), 20).shape == (3, encoder.features_dim)
            torch.testing.assert_close(encoder(fixed), encode_varying(encoder, padded.reshape(3, -1), 20),
                                       rtol=1e-5, atol=1e-5)


def test_learned_displacement_loss_decreases():
    encoder = build(FutureLearnPolicy).eval().features_extractor
    fixed, _ = frames()
    obs = fixed.reshape(3, 4, 33)
    robots, humans = obs[..., :8], obs[..., 8:].reshape(3, 4, 5, 5)
    target = torch.ones(3, encoder.horizon, 5, 2)
    optimizer = torch.optim.Adam(encoder.future_head.parameters(), lr=.01)
    losses = []
    for _ in range(40):
        optimizer.zero_grad()
        loss = (encoder.displacement(robots, humans) - target).square().mean()
        loss.backward()
        assert encoder.future_head.weight.grad is not None
        optimizer.step()
        losses.append(loss.item())
    assert losses[-1] < losses[0] * .25

import importlib

import numpy as np
import pytest
import torch
from gymnasium.spaces import Box

from crowd_nav.algorithms.kinematicrl.gated_transformer import KinematicRLPolicy
from p4.prototypes.kinematic_handoff.pooling import MaxPoolEncoder, MaxPoolPolicy, masked_max, use_pooling
from p4.prototypes.kinematic_handoff.varying import encode_varying

CONFIG = dict(embed_dim=16, num_heads=2, features_dim=32, dropout=0.2, last_layer_dim_pi=32, last_layer_dim_vf=32,
              n_past=4, handle_pad_obs=False, robot_state_dims=8, human_state_dims=5, max_human_num=5)
OBS, ACT = Box(-np.inf, np.inf, (132,), np.float32), Box(-1., 1., (2,), np.float32)


def native_policy_class():
    return importlib.import_module("crowd_nav.algorithms.kinematicrl.kinematicRL").KinematicRLPolicy


def build(cls, seed=3):
    torch.manual_seed(seed)
    return cls(OBS, ACT, lambda _: 1e-3, policy_config=dict(CONFIG))


def frames(b=3):
    """Five-person stacked frames (b, 4, 33) and the same people in 20 padded slots with a mask."""
    torch.manual_seed(11)
    fixed = torch.randn(b, 4, 33)
    padded = torch.zeros(b, 4, 8 + 20 * 6)
    padded[..., :33] = fixed
    padded[..., 33:8 + 100] = 50 * torch.randn(b, 4, 75)  # junk in the 15 invalid slots
    padded[..., -20:-15] = 1
    return fixed.reshape(b, -1), padded


@pytest.fixture(autouse=True)
def restore_native_class():
    yield
    use_pooling("mean")


def test_mean_switch_is_bitwise_mother_and_max_keeps_rng_stream():
    use_pooling("mean")
    assert native_policy_class() is KinematicRLPolicy
    mother, switched = build(KinematicRLPolicy).eval(), build(native_policy_class()).eval()
    obs = frames()[0]
    with torch.no_grad():
        for a, b in zip(mother(obs, deterministic=True), switched(obs, deterministic=True)):
            assert torch.equal(a, b)
    use_pooling("max")
    assert native_policy_class() is MaxPoolPolicy
    maxed = build(native_policy_class())
    assert type(maxed.features_extractor) is MaxPoolEncoder
    # same parameters and same init draws: the switch leaves the seed stream untouched
    assert all(torch.equal(a, b) for a, b in zip(mother.state_dict().values(), maxed.state_dict().values()))
    assert list(mother.state_dict()) == list(maxed.state_dict())


def test_masked_max_ignores_invalid_slots_and_equals_torch_max_when_full():
    torch.manual_seed(5)
    x, mask = torch.randn(6, 20, 8), torch.zeros(6, 20, dtype=torch.bool)
    mask[:, :5] = True
    junk = x.clone()
    junk[:, 5:] = 1e6
    assert torch.equal(masked_max(x, mask), masked_max(junk, mask))
    assert torch.equal(masked_max(x, mask), x[:, :5].max(dim=1).values)
    assert torch.equal(masked_max(x, torch.ones(6, 20, dtype=torch.bool)), torch.max(x, dim=1).values)


def test_encode_varying_max_ignores_padding():
    encoder = build(MaxPoolPolicy).eval().features_extractor
    _, padded = frames()
    changed = padded.clone()
    changed[..., 33:8 + 100] = -padded[..., 33:8 + 100] + 7
    with torch.no_grad():
        torch.testing.assert_close(encode_varying(encoder, padded.reshape(3, -1), 20),
                                   encode_varying(encoder, changed.reshape(3, -1), 20), atol=0, rtol=0)


def test_fixed_and_masked_paths_agree_under_max():
    encoder = build(MaxPoolPolicy).eval().features_extractor
    fixed, padded = frames()
    with torch.no_grad():
        expected = encoder(fixed)  # training path: forward_fixed_human
        actual = encode_varying(encoder, padded.reshape(3, -1), 20)  # evaluation path
        mean_encoder = build(KinematicRLPolicy).eval().features_extractor
    torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-5)
    assert not torch.allclose(expected, mean_encoder(fixed))  # max really differs from mean


@pytest.mark.parametrize("path", ["fixed", "masked"])
def test_gradient_reaches_encoder(path):
    policy = build(MaxPoolPolicy)
    fixed, padded = frames()
    encoder = policy.features_extractor
    if path == "masked":
        encoder.forward_method = lambda obs: encode_varying(encoder, obs, 20)
    obs = fixed if path == "fixed" else padded.reshape(3, -1)
    values, log_prob, _ = policy.evaluate_actions(obs, torch.zeros(3, 2))
    (values.sum() + log_prob.sum()).backward()
    for module in (encoder.embedding, encoder.spatial_encoder, encoder.temporal_encoder, encoder.output_layer):
        grads = [p.grad for p in module.parameters()]
        assert all(g is not None and torch.isfinite(g).all() for g in grads)
        assert any(g.abs().sum() > 0 for g in grads)


def test_all_empty_rows_and_frames_are_finite():
    x = torch.randn(4, 20, 8, requires_grad=True)
    mask = torch.zeros(4, 20, dtype=torch.bool)
    mask[0, :3] = True
    out = masked_max(x, mask)
    assert torch.isfinite(out).all() and torch.equal(out[1:], torch.zeros(3, 8))
    out.sum().backward()
    assert torch.isfinite(x.grad).all() and torch.equal(x.grad[1:], torch.zeros(3, 20, 8))

    policy = build(MaxPoolPolicy)
    encoder = policy.features_extractor
    _, padded = frames()
    padded[:, :2, -20:] = 0  # two stacked frames with nobody visible
    padded[2, :, -20:] = 0  # one sample with nobody visible in any frame
    out = encode_varying(encoder, padded.reshape(3, -1), 20)
    assert torch.isfinite(out).all()
    out.sum().backward()
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in policy.parameters())

"""P4 direction D arm ego (--repr ego), and bitwise equality of every world arm with commit f615fae."""

import importlib
import math
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from crowd_nav.algorithms.kinematicrl.gated_transformer import KinematicRLPolicy, SpatialTemporalEncoder
from p4.prototypes.kinematic_handoff.pooling import ARMS, EgoEncoder, EgoPolicy, arm_name, arm_of, repr_of, use_pooling
from p4.prototypes.kinematic_handoff.varying import encode_varying
from test_kinematic_pooling import build, frames

REPO = Path(__file__).resolve().parents[1]
WORLD = ["mean", "max", "smax", "lse", "pma", "ts"]


@pytest.fixture(autouse=True)
def restore_native_class():
    yield
    use_pooling("mean")


def masked(encoder):
    return lambda obs: encode_varying(encoder, obs, 20)


@pytest.fixture(scope="module")
def old(tmp_path_factory):
    """pooling.py and varying.py exactly as committed in f615fae, imported as a separate package."""
    root = tmp_path_factory.mktemp("old")
    package = root / "oldf615fae"
    package.mkdir(parents=True, exist_ok=True)
    (package / "__init__.py").write_text("")
    for name in ("pooling.py", "varying.py"):
        (package / name).write_text(subprocess.check_output(
            ["git", "show", f"f615fae:p4/prototypes/kinematic_handoff/{name}"], cwd=REPO, text=True))
    sys.path.insert(0, str(root))
    try:
        yield importlib.import_module("oldf615fae.pooling"), importlib.import_module("oldf615fae.varying")
    finally:
        sys.path.remove(str(root))


@pytest.mark.parametrize("name", WORLD)
def test_world_arms_are_bitwise_f615fae(old, name):
    old_pooling, old_varying = old
    use_pooling(name if name != "ts" else "mean", "ts" if name == "ts" else "st")  # default repr world
    new_cls = importlib.import_module("crowd_nav.algorithms.kinematicrl.kinematicRL").KinematicRLPolicy
    assert new_cls is ARMS[name]
    a, b = build(old_pooling.ARMS[name]), build(new_cls)
    assert arm_of(b.features_extractor) == name and repr_of(b.features_extractor) == "world"
    assert list(a.state_dict()) == list(b.state_dict())
    assert all(torch.equal(x, y) for x, y in zip(a.state_dict().values(), b.state_dict().values()))
    fixed, padded = frames()
    padded[:, :2, -20:] = 0  # two frames with nobody visible
    padded[0, 2, -18:] = 0  # one frame with two people
    with torch.no_grad():
        for training in (False, True):  # train mode: dropout draws from the same reseeded stream
            a.set_training_mode(training), b.set_training_mode(training)
            torch.manual_seed(9)
            fa = (a.features_extractor(fixed), old_varying.encode_varying(a.features_extractor, padded.reshape(3, -1), 20),
                  a(fixed, deterministic=True)[0])
            torch.manual_seed(9)
            fb = (b.features_extractor(fixed), encode_varying(b.features_extractor, padded.reshape(3, -1), 20),
                  b(fixed, deterministic=True)[0])
            assert all(torch.equal(x, y) for x, y in zip(fa, fb))


def test_ego_arm_switch_and_parameters():
    assert arm_name("mean", "st", "ego") == "ego" and arm_name("mean") == "mean"
    for pooling, order in (("max", "st"), ("mean", "ts")):
        with pytest.raises(ValueError):
            arm_name(pooling, order, "ego")
    use_pooling("mean", "st", "ego")
    assert importlib.import_module("crowd_nav.algorithms.kinematicrl.kinematicRL").KinematicRLPolicy is EgoPolicy
    mother = build(KinematicRLPolicy)
    after_mother = torch.rand(4)
    ego = build(EgoPolicy)
    assert torch.equal(after_mother, torch.rand(4))
    assert list(mother.state_dict()) == list(ego.state_dict())
    assert all(torch.equal(x, y) for x, y in zip(mother.state_dict().values(), ego.state_dict().values()))
    assert arm_of(ego.features_extractor) == "ego" and repr_of(ego.features_extractor) == "ego"


def test_ego_token_by_hand():
    # robot at (1, 2) heading +y at v=1, w=0.4; goal straight ahead 3 m
    robot = torch.tensor([1., 2., math.pi / 2, 1., .4, 1., 5., .3])
    humans = torch.tensor([[1., 4., 0., 1., .3],   # ahead, moving with the robot: relative velocity 0
                           [3., 2., 1., 1., .2]])  # to the right; relative velocity world (1, 0) = robot's right
    r, h = EgoEncoder.transform_to_polar(robot, humans)
    torch.testing.assert_close(r, torch.tensor([3., 0., 1., .4, 0.]))
    torch.testing.assert_close(h[:, [0, 1, 4]], torch.tensor([[2., 0., .6], [2., -math.pi / 2, .5]]))
    torch.testing.assert_close(h[:, 2], torch.tensor([0., 1.]))
    torch.testing.assert_close(h[1, 3], torch.tensor(-math.pi / 2))
    wr, wh = SpatialTemporalEncoder.transform_to_polar(robot, humans)  # world: only entries r4, h2, h3 differ
    assert torch.equal(wr[:4], r[:4]) and torch.equal(wh[:, [0, 1, 4]], h[:, [0, 1, 4]])
    torch.testing.assert_close(wr[4], torch.tensor(math.pi / 2))
    torch.testing.assert_close(wh[:, 2], torch.tensor([1., math.sqrt(2)]))


def rotate_scene(obs, alpha, centre, shift):
    """obs (..., 33) five-person frames; rotate everything by alpha about centre, then translate by shift."""
    c, s = math.cos(alpha), math.sin(alpha)
    rot = torch.tensor([[c, -s], [s, c]])
    out = obs.clone()
    point = lambda xy: (xy - centre) @ rot.T + centre + shift
    out[..., 0:2] = point(obs[..., 0:2])
    out[..., 2] = obs[..., 2] + alpha
    out[..., 5:7] = point(obs[..., 5:7])
    people = obs[..., 8:].reshape(*obs.shape[:-1], 5, 5)
    moved = people.clone()
    moved[..., 0:2] = point(people[..., 0:2])
    moved[..., 2:4] = people[..., 2:4] @ rot.T
    out[..., 8:] = moved.reshape(*obs.shape[:-1], 25)
    return out


def angle_gap(a, b):
    return torch.atan2(torch.sin(a - b), torch.cos(a - b)).abs()


def test_ego_tokens_are_invariant_to_rotating_and_translating_the_scene():
    encoder = build(EgoPolicy).eval().features_extractor
    fixed, _ = frames()
    obs = fixed.reshape(3, 4, 33)
    for alpha, centre, shift in ((0.9, (2., -3.), (5., 1.)), (-2.7, (-1., 0.5), (-4., 7.)), (math.pi, (0., 0.), (0., 0.))):
        moved = rotate_scene(obs, alpha, torch.tensor(centre), torch.tensor(shift))
        tokens = encoder._reshape_obs_fixed_human(fixed)
        tokens_moved = encoder._reshape_obs_fixed_human(moved.reshape(3, -1))
        angles = [1, 3, 5 + 1]  # theta_h, theta_vh, theta_g (robot entry 1 sits at token column 6)
        plain = [i for i in range(10) if i not in angles]
        torch.testing.assert_close(tokens_moved[..., plain], tokens[..., plain], atol=1e-5, rtol=1e-5)
        assert (angle_gap(tokens_moved[..., angles], tokens[..., angles]) < 1e-4).all()
        with torch.no_grad():
            torch.testing.assert_close(encoder(moved.reshape(3, -1)), encoder(fixed), atol=1e-4, rtol=1e-4)
        world = build(KinematicRLPolicy).features_extractor  # sanity: the world token is not invariant
        assert not torch.allclose(world._reshape_obs_fixed_human(moved.reshape(3, -1)),
                                  world._reshape_obs_fixed_human(fixed), atol=1e-3)


def test_ego_masked_path_ignores_padding():
    encoder = build(EgoPolicy).eval().features_extractor
    _, padded = frames()
    padded[0, 1, -20:] = 0  # one frame with nobody
    padded[1, 0, -17:] = 0  # one frame with three people
    changed = padded.clone()
    changed[..., 33:8 + 100] = -padded[..., 33:8 + 100] + 7
    changed[1, 0, 8 + 15:33] = 1e3  # people 4-5 of that frame are masked out
    with torch.no_grad():
        torch.testing.assert_close(masked(encoder)(padded.reshape(3, -1)), masked(encoder)(changed.reshape(3, -1)),
                                   atol=0, rtol=0)


def test_ego_five_unmasked_equals_twenty_masked_slots():
    encoder = build(EgoPolicy).eval().features_extractor
    fixed, padded = frames()
    with torch.no_grad():
        expected = encoder(fixed)  # training path: forward_fixed_human
        actual = masked(encoder)(padded.reshape(3, -1))  # evaluation path
        mother = build(KinematicRLPolicy).eval().features_extractor(fixed)
        torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)
        assert not torch.allclose(expected, mother)
        torch.testing.assert_close(encoder(fixed[:1]), expected[:1], atol=1e-5, rtol=1e-5)  # batch 1, as in rollouts
        torch.testing.assert_close(masked(encoder)(padded[:1].reshape(1, -1)), expected[:1], atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("path", ["fixed", "masked"])
def test_ego_gradient_reaches_every_module(path):
    policy = build(EgoPolicy)
    encoder = policy.features_extractor
    fixed, padded = frames()
    if path == "masked":
        encoder.forward_method = masked(encoder)
    values, log_prob, _ = policy.evaluate_actions(fixed if path == "fixed" else padded.reshape(3, -1), torch.zeros(3, 2))
    (values.sum() + log_prob.sum()).backward()
    for module in (encoder.embedding, encoder.spatial_encoder, encoder.temporal_encoder, encoder.output_layer):
        grads = [p.grad for p in module.parameters()]
        assert all(g is not None and torch.isfinite(g).all() for g in grads)
        assert any(g.abs().sum() > 0 for g in grads)


def test_ego_empty_frames_are_finite_with_finite_gradients():
    policy = build(EgoPolicy)
    _, padded = frames()
    padded[:, :2, -20:] = 0  # two stacked frames with nobody visible
    padded[2, :, -20:] = 0  # one sample with nobody visible in any frame
    out = masked(policy.features_extractor)(padded.reshape(3, -1))
    assert torch.isfinite(out).all()
    out.sum().backward()
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in policy.parameters())

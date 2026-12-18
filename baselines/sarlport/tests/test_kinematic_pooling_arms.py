"""P4 direction D arms smax / lse / pma / sgmax / ts / tsmax, and bitwise equality of mean / max with commit 07c4073."""

import importlib
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from crowd_nav.algorithms.kinematicrl.gated_transformer import KinematicRLPolicy
from p4.prototypes.kinematic_handoff.pooling import (ARMS, LSEEncoder, MaxPoolPolicy, SparseGatedMaxEncoder, arm_name,
                                                     arm_of, masked_lse, masked_max, signed_max, sparsemax,
                                                     use_pooling)
from p4.prototypes.kinematic_handoff.varying import encode_varying
from test_kinematic_pooling import ACT, CONFIG, OBS, build, frames

NEW = ["smax", "lse", "pma", "sgmax", "ts", "group", "tsmax", "tssmax"]
D = CONFIG["embed_dim"]
EXTRA = {"smax": 0, "lse": D, "pma": 5 * D + D + 2 * (D * D + D), "sgmax": 5 * D + D + D * D + D, "ts": 0,
         "group": 5 * D + D + D * D, "tsmax": 0, "tssmax": 0}
REPO = Path(__file__).resolve().parents[1]


@pytest.fixture(autouse=True)
def restore_native_class():
    yield
    use_pooling("mean")


def masked(encoder):
    return lambda obs: encode_varying(encoder, obs, 20)


@pytest.fixture(scope="module")
def old(tmp_path_factory):
    """pooling.py and varying.py exactly as committed in 07c4073, imported as a separate package."""
    root = tmp_path_factory.mktemp("old")
    package = root / "old07c4073"
    package.mkdir(parents=True, exist_ok=True)
    (package / "__init__.py").write_text("")
    for name in ("pooling.py", "varying.py"):
        (package / name).write_text(subprocess.check_output(
            ["git", "show", f"07c4073:p4/prototypes/kinematic_handoff/{name}"], cwd=REPO, text=True))
    sys.path.insert(0, str(root))
    try:
        yield importlib.import_module("old07c4073.pooling"), importlib.import_module("old07c4073.varying")
    finally:
        sys.path.remove(str(root))


@pytest.mark.parametrize("name", ["mean", "max"])
def test_mean_and_max_are_bitwise_07c4073(old, name):
    old_pooling, old_varying = old
    old_cls = {"mean": KinematicRLPolicy, "max": old_pooling.MaxPoolPolicy}[name]
    use_pooling(name)
    new_cls = importlib.import_module("crowd_nav.algorithms.kinematicrl.kinematicRL").KinematicRLPolicy
    a, b = build(old_cls), build(new_cls)
    assert type(b) is {"mean": KinematicRLPolicy, "max": MaxPoolPolicy}[name] and arm_of(b.features_extractor) == name
    assert list(a.state_dict()) == list(b.state_dict())
    assert all(torch.equal(x, y) for x, y in zip(a.state_dict().values(), b.state_dict().values()))
    fixed, padded = frames()
    padded[:, :2, -20:] = 0  # two frames with nobody visible
    padded[0, 2, -18:] = 0  # one frame with two people
    with torch.no_grad():
        for training in (False, True):  # train mode: dropout draws from the same reseeded stream
            a.set_training_mode(training), b.set_training_mode(training)
            torch.manual_seed(9)
            fa = (a.features_extractor(fixed), old_varying.encode_varying(a.features_extractor, padded.reshape(3, -1), 20))
            torch.manual_seed(9)
            fb = (b.features_extractor(fixed), encode_varying(b.features_extractor, padded.reshape(3, -1), 20))
            assert all(torch.equal(x, y) for x, y in zip(fa, fb))
        torch.manual_seed(9)
        acts_a = a(fixed, deterministic=True)
        torch.manual_seed(9)
        acts_b = b(fixed, deterministic=True)
    assert all(torch.equal(x, y) for x, y in zip(acts_a, acts_b))


@pytest.mark.parametrize("name", NEW)
def test_construction_keeps_mother_parameters_and_rng_stream(name):
    mother = build(KinematicRLPolicy)
    after_mother = torch.rand(4)
    arm = build(ARMS[name])
    after_arm = torch.rand(4)
    assert torch.equal(after_mother, after_arm)
    state, reference = arm.state_dict(), mother.state_dict()
    assert set(reference) <= set(state)
    assert all(torch.equal(reference[k], state[k]) for k in reference)
    assert sum(p.numel() for p in arm.parameters()) - sum(p.numel() for p in mother.parameters()) == EXTRA[name]
    assert arm_of(arm.features_extractor) == name


def test_extra_parameters_at_formal_size():
    config = dict(CONFIG, embed_dim=128, features_dim=128)
    counts = {}
    for name in ["mean"] + NEW:
        torch.manual_seed(0)
        policy = ARMS[name](OBS, ACT, lambda _: 1e-3, policy_config=dict(config))
        counts[name] = sum(p.numel() for p in policy.parameters())
    assert {k: counts[k] - counts["mean"] for k in NEW} == {"smax": 0, "lse": 128, "pma": 33792, "sgmax": 17280,
                                                             "ts": 0, "group": 17152, "tsmax": 0,
                                                             "tssmax": 0}


@pytest.mark.parametrize("name", NEW)
def test_masked_path_ignores_padding(name):
    encoder = build(ARMS[name]).eval().features_extractor
    _, padded = frames()
    padded[0, 1, -20:] = 0  # one frame with nobody
    padded[1, 0, -17:] = 0  # one frame with three people
    changed = padded.clone()
    changed[..., 33:8 + 100] = -padded[..., 33:8 + 100] + 7
    changed[1, 0, 8 + 15:33] = 1e3  # people 4-5 of that frame are masked out
    with torch.no_grad():
        torch.testing.assert_close(masked(encoder)(padded.reshape(3, -1)), masked(encoder)(changed.reshape(3, -1)),
                                   atol=0, rtol=0)


@pytest.mark.parametrize("name", NEW)
def test_five_unmasked_equals_twenty_masked_slots(name):
    encoder = build(ARMS[name]).eval().features_extractor
    fixed, padded = frames()
    with torch.no_grad():
        expected = encoder(fixed)  # training path: forward_fixed_human
        actual = masked(encoder)(padded.reshape(3, -1))  # evaluation path
        mean = build(KinematicRLPolicy).eval().features_extractor(fixed)
    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)
    assert not torch.allclose(expected, mean)
    with torch.no_grad():  # batch 1, as in rollouts and evaluation
        torch.testing.assert_close(encoder(fixed[:1]), expected[:1], atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(masked(encoder)(padded[:1].reshape(1, -1)), expected[:1], atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("name", NEW)
@pytest.mark.parametrize("path", ["fixed", "masked"])
def test_gradient_reaches_every_module(name, path):
    policy = build(ARMS[name])
    encoder = policy.features_extractor
    fixed, padded = frames()
    if path == "masked":
        encoder.forward_method = masked(encoder)
    values, log_prob, _ = policy.evaluate_actions(fixed if path == "fixed" else padded.reshape(3, -1), torch.zeros(3, 2))
    (values.sum() + log_prob.sum()).backward()
    groups = [list(m.parameters()) for m in (encoder.embedding, encoder.spatial_encoder, encoder.temporal_encoder,
                                             encoder.output_layer)]
    groups += [[p] for n, p in encoder.named_parameters() if n.startswith(("lse_", "pma", "sgmax", "group"))]
    for grads in ([p.grad for p in g] for g in groups):
        assert all(g is not None and torch.isfinite(g).all() for g in grads)
        assert any(g.abs().sum() > 0 for g in grads)


@pytest.mark.parametrize("name", NEW)
def test_empty_frames_are_finite_with_finite_gradients(name):
    policy = build(ARMS[name])
    encoder = policy.features_extractor
    _, padded = frames()
    padded[:, :2, -20:] = 0  # two stacked frames with nobody visible
    padded[2, :, -20:] = 0  # one sample with nobody visible in any frame
    out = masked(encoder)(padded.reshape(3, -1))
    assert torch.isfinite(out).all()
    out.sum().backward()
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in policy.parameters())


def test_time_first_ignores_a_slot_in_frames_where_it_is_empty():
    encoder = build(ARMS["ts"]).eval().features_extractor
    _, padded = frames()
    padded[:, :2, -16] = 0  # person 5 appears only in frames 3 and 4
    changed = padded.clone()
    changed[:, :2, 8 + 20:8 + 25] = 1e3
    gone = padded.clone()
    gone[:, -1, -16] = 0  # absent in the last frame: does not enter the spatial block at all
    with torch.no_grad():
        torch.testing.assert_close(masked(encoder)(padded.reshape(3, -1)), masked(encoder)(changed.reshape(3, -1)),
                                   atol=0, rtol=0)
        assert not torch.allclose(masked(encoder)(padded.reshape(3, -1)), masked(encoder)(gone.reshape(3, -1)))


def pool_inputs():
    torch.manual_seed(5)
    x, mask = torch.randn(6, 20, 8), torch.zeros(6, 20, dtype=torch.bool)
    mask[:, :5] = True
    mask[1, 5:9] = True
    mask[2] = False
    junk = x.clone()
    junk[~mask] = -1e6
    return x, mask, junk


def test_signed_max_keeps_sign_of_largest_magnitude():
    x, mask, junk = pool_inputs()
    out = signed_max(x, mask)
    assert torch.equal(out, signed_max(junk, mask)) and torch.equal(out[2], torch.zeros(8))
    for row in (0, 1, 3):
        valid = x[row, mask[row]]
        assert torch.equal(out[row], valid.gather(0, valid.abs().argmax(0, keepdim=True))[0])
    assert (out < 0).any()


def test_lse_limits_padding_and_empty_rows():
    x, mask, junk = pool_inputs()
    rows = mask.any(1)
    mean = (x * mask.unsqueeze(-1)).sum(1)[rows] / mask.sum(1, keepdim=True)[rows]
    peak = x.masked_fill(~mask.unsqueeze(-1), float("-inf")).max(1).values[rows]
    # float64: in float32, tau*log(...) at tau=1e4 loses ~1e-3 to cancellation, hiding the limit
    wide = masked_lse(x.double(), mask, torch.full((8,), 1e6, dtype=torch.float64))[rows]
    torch.testing.assert_close(wide, mean.double(), atol=1e-5, rtol=0)
    small = masked_lse(x, mask, torch.full((8,), 1e-3))[rows]
    assert ((peak - small).abs() < 5e-3).all()  # tau*log(N) gap at most 1e-3*log(9)
    tau = torch.rand(8) + 0.5
    assert torch.equal(masked_lse(x, mask, tau), masked_lse(junk, mask, tau))
    assert torch.equal(masked_lse(x, mask, tau)[2], torch.zeros(8))
    rho = torch.zeros(8, requires_grad=True)
    y = x.clone().requires_grad_()
    masked_lse(y, mask, torch.nn.functional.softplus(rho) + 1e-3).sum().backward()
    assert torch.isfinite(y.grad).all() and torch.isfinite(rho.grad).all() and torch.equal(y.grad[2], torch.zeros(20, 8))
    encoder = build(ARMS["lse"]).features_extractor
    assert isinstance(encoder, LSEEncoder)
    torch.testing.assert_close(torch.nn.functional.softplus(encoder.lse_rho) + 1e-3, torch.ones(D))


def test_sparsemax_is_a_sparse_distribution_over_valid_slots():
    torch.testing.assert_close(sparsemax(torch.tensor([[2., 1., -1.]]), torch.ones(1, 3, dtype=torch.bool)),
                               torch.tensor([[1., 0., 0.]]))
    torch.testing.assert_close(sparsemax(torch.tensor([[.5, .4, .1]]), torch.ones(1, 3, dtype=torch.bool)),
                               torch.tensor([[.5, .4, .1]]))
    _, mask, _ = pool_inputs()
    logits = (3 * torch.randn(6, 20)).requires_grad_()
    junk = logits.detach().clone()
    junk[~mask] = 1e6
    p = sparsemax(logits, mask)
    assert torch.equal(p, sparsemax(junk, mask))
    assert (p >= 0).all() and torch.equal(p[~mask], torch.zeros(int((~mask).sum())))
    rows = mask.any(1)
    torch.testing.assert_close(p.sum(1)[rows], torch.ones(int(rows.sum())))
    assert torch.equal(p[2], torch.zeros(20))
    assert (p[mask] == 0).any()  # some valid people get exactly zero weight
    (p * torch.randn(6, 20)).sum().backward()
    assert torch.isfinite(logits.grad).all()


def test_order_ts_takes_mean_max_or_smax_pooling():
    assert arm_name("mean", "ts") == "ts" and arm_name("max", "ts") == "tsmax" and arm_name("smax", "ts") == "tssmax" and arm_name("lse") == "lse"
    assert arm_name("max") == "max" and arm_name("mean") == "mean"
    for pooling in ("lse", "pma", "sgmax", "group"):
        with pytest.raises(ValueError):
            arm_name(pooling, "ts")
    with pytest.raises(ValueError):
        arm_name("max", "ts", "ego")


def gate_inputs():
    encoder = build(ARMS["sgmax"]).eval().features_extractor
    assert isinstance(encoder, SparseGatedMaxEncoder)
    x, mask, _ = pool_inputs()
    torch.manual_seed(6)
    features, robot = 3 * torch.randn(6, 20, D), torch.randn(6, 5)
    qw, qb, kw, kb = encoder.sgmax
    query = torch.nn.functional.linear(robot, qw, qb)
    alpha = sparsemax((torch.nn.functional.linear(features, kw, kb) @ query.unsqueeze(-1)).squeeze(-1) / D ** .5, mask)
    return encoder, features, mask, robot, query, alpha


def test_sgmax_is_the_gated_max_over_the_sparsemax_support():
    encoder, features, mask, robot, _, alpha = gate_inputs()
    with torch.no_grad():
        out = encoder.pool(features, mask, robot)
    for row in range(6):
        support = mask[row] & (alpha[row] > 0)
        if not support.any():
            assert torch.equal(out[row], torch.zeros(D))
            continue
        gated = alpha[row, support, None] / (alpha[row].max() + 1e-6) * features[row, support]
        torch.testing.assert_close(out[row], gated.max(0).values, atol=0, rtol=0)
    assert torch.equal(out[2], torch.zeros(D))  # row with nobody valid
    assert ((alpha > 0).sum(1)[mask.any(1)] < mask.sum(1)[mask.any(1)]).any()  # some valid people are gated out
    assert not torch.allclose(out, masked_max(features, mask))


def test_sgmax_ignores_features_of_people_with_zero_gate():
    encoder, features, mask, robot, query, alpha = gate_inputs()
    _, _, kw, _ = encoder.sgmax
    away = (kw.T @ query.unsqueeze(-1)).squeeze(-1).detach()  # moving z along -away only lowers that person's logit
    gone = mask & (alpha == 0)
    assert gone.any()
    changed = features.clone()
    changed[gone] = features[gone] - 50 * (away / away.norm(dim=1, keepdim=True)).unsqueeze(1).expand(-1, 20, -1)[gone]
    with torch.no_grad():
        out = encoder.pool(features, mask, robot)
        torch.testing.assert_close(encoder.pool(changed, mask, robot), out, atol=0, rtol=0)
        torch.testing.assert_close(encoder.pool(features, mask & (alpha > 0), robot), out, atol=0, rtol=0)


def test_group_train_and_eval_modes_agree_without_dropout():
    torch.manual_seed(3)
    policy = ARMS["group"](OBS, ACT, lambda _: 1e-3, policy_config=dict(CONFIG, dropout=0.))
    encoder = policy.features_extractor
    fixed, padded = frames()
    with torch.no_grad():
        outs = []
        for training in (True, False):  # grouping and merge use no randomness and no mode switch
            policy.set_training_mode(training)
            outs.append((encoder(fixed), masked(encoder)(padded.reshape(3, -1))))
    for x, y in zip(*outs):  # not bitwise: eval mode takes torch's attention fast path (mother differs by ~2e-7 too)
        torch.testing.assert_close(x, y, atol=1e-5, rtol=1e-5)


def test_group_output_is_invariant_to_slot_order():
    encoder = build(ARMS["group"]).eval().features_extractor
    fixed, padded = frames()
    people = fixed.reshape(3, 4, 33)[..., 8:].reshape(3, 4, 5, 5)
    order = torch.tensor([3, 0, 4, 2, 1])
    shuffled = fixed.reshape(3, 4, 33).clone()
    shuffled[..., 8:] = people[:, :, order].reshape(3, 4, 25)
    slots = torch.tensor([7, 0, 13, 2, 19])  # the five people moved to other of the 20 slots, junk elsewhere
    moved = padded.clone()
    moved[..., 8:8 + 100] = 50 * torch.randn(3, 4, 100)
    view = moved[..., 8:8 + 100].reshape(3, 4, 20, 5)
    view[:, :, slots] = people
    moved[..., 8:8 + 100] = view.reshape(3, 4, 100)
    moved[..., -20:] = 0
    moved[..., -20 + slots] = 1
    with torch.no_grad():
        expected = encoder(fixed)
        torch.testing.assert_close(encoder(shuffled.reshape(3, -1)), expected, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(encode_varying(encoder, moved.reshape(3, -1), 20), expected, atol=1e-5, rtol=1e-5)


def test_group_spatial_attention_stays_inside_groups():
    encoder = build(ARMS["group"]).eval().features_extractor
    fixed, _ = frames()
    seen = []
    encoder.spatial_encoder.register_forward_hook(lambda m, i, o: seen.append(o.reshape(3, 4, 5, -1)))
    distance = encoder._reshape_obs_fixed_human(fixed)[:, -1, :, 0]
    order = distance.argsort(dim=1)
    changed = fixed.reshape(3, 4, 33).clone()
    for row in range(3):  # velocity of the farthest person (its own group of one) changes, distances do not
        far = int(order[row, -1])
        changed[row, :, 8 + 5 * far + 2:8 + 5 * far + 4] += 3.
    with torch.no_grad():
        encoder(fixed), encoder(changed.reshape(3, -1))
    for row in range(3):
        rest = order[row, :4]
        torch.testing.assert_close(seen[1][row][:, rest], seen[0][row][:, rest], atol=0, rtol=0)
        assert not torch.allclose(seen[1][row][:, order[row, -1]], seen[0][row][:, order[row, -1]])
    pair = order[:, :2]  # the two nearest form one group: changing the nearest changes the second
    changed = fixed.reshape(3, 4, 33).clone()
    for row in range(3):
        near = int(pair[row, 0])
        changed[row, :, 8 + 5 * near + 2:8 + 5 * near + 4] += 3.
    seen.clear()
    with torch.no_grad():
        encoder(fixed), encoder(changed.reshape(3, -1))
    for row in range(3):
        assert not torch.allclose(seen[1][row][:, pair[row, 1]], seen[0][row][:, pair[row, 1]])
        torch.testing.assert_close(seen[1][row][:, order[row, 2:]], seen[0][row][:, order[row, 2:]], atol=0, rtol=0)


def test_group_merge_parameters_get_gradient_from_five_people():
    policy = build(ARMS["group"])
    fixed, _ = frames()
    values, log_prob, _ = policy.evaluate_actions(fixed, torch.zeros(3, 2))
    (values.sum() + log_prob.sum()).backward()
    assert len(policy.features_extractor.group) == 3  # Wq, bq, Wk: no key bias
    assert all(p.grad.abs().sum() > 0 for p in policy.features_extractor.group)


def test_tsmax_is_ts_with_the_people_mean_replaced_by_max():
    ts, tsmax = build(ARMS["ts"]).eval(), build(ARMS["tsmax"]).eval()
    assert list(ts.state_dict()) == list(tsmax.state_dict())
    assert all(torch.equal(x, y) for x, y in zip(ts.state_dict().values(), tsmax.state_dict().values()))
    fixed, padded = frames()
    padded[0, -1, -18:] = 0  # last frame of sample 0: two people
    spatial, pooled = [], []
    encoder = tsmax.features_extractor
    encoder.spatial_encoder.register_forward_hook(lambda m, i, o: spatial.append(o))
    encoder.output_layer.register_forward_hook(lambda m, i, o: pooled.append(i[0][:, :D]))
    with torch.no_grad():
        out = encoder(fixed)
        masked(encoder)(padded.reshape(3, -1))
        assert not torch.allclose(out, ts.features_extractor(fixed))
    assert torch.equal(pooled[0], spatial[0].max(dim=1).values)  # training path: every person
    assert torch.equal(pooled[1][0], spatial[1][0, :2].max(dim=0).values)  # masked path: valid people only
    assert torch.equal(pooled[1][1:], spatial[1][1:, :5].max(dim=1).values)


def test_tsmax_ignores_arbitrary_values_of_masked_people():
    encoder = build(ARMS["tsmax"]).eval().features_extractor
    _, padded = frames()
    padded[0, -1, -17:] = 0  # last frame: people 4-5 masked
    padded[1, :2, -16] = 0  # person 5 present only in frames 3-4
    changed = padded.clone()
    torch.manual_seed(4)
    junk = 1e4 * torch.randn_like(changed)
    hidden = torch.zeros_like(changed, dtype=torch.bool)
    for b, f in zip(*torch.nonzero(torch.ones(3, 4), as_tuple=True)):
        for slot in torch.nonzero(padded[b, f, -20:] == 0).flatten():
            hidden[b, f, 8 + 5 * slot:8 + 5 * slot + 5] = True
    changed[hidden] = junk[hidden]
    with torch.no_grad():
        torch.testing.assert_close(masked(encoder)(padded.reshape(3, -1)), masked(encoder)(changed.reshape(3, -1)),
                                   atol=0, rtol=0)


def test_tsmax_is_invariant_to_person_order():
    encoder = build(ARMS["tsmax"]).eval().features_extractor
    fixed, padded = frames()
    people = fixed.reshape(3, 4, 33)[..., 8:].reshape(3, 4, 5, 5)
    order = torch.tensor([3, 0, 4, 2, 1])
    shuffled = fixed.reshape(3, 4, 33).clone()
    shuffled[..., 8:] = people[:, :, order].reshape(3, 4, 25)
    slots = torch.tensor([7, 0, 13, 2, 19])  # the five people moved to other of the 20 slots, junk elsewhere
    moved = padded.clone()
    moved[..., 8:8 + 100] = 50 * torch.randn(3, 4, 100)
    view = moved[..., 8:8 + 100].reshape(3, 4, 20, 5)
    view[:, :, slots] = people
    moved[..., 8:8 + 100] = view.reshape(3, 4, 100)
    moved[..., -20:] = 0
    moved[..., -20 + slots] = 1
    with torch.no_grad():
        expected = encoder(fixed)
        torch.testing.assert_close(encoder(shuffled.reshape(3, -1)), expected, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(masked(encoder)(padded.reshape(3, -1)), expected, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(masked(encoder)(moved.reshape(3, -1)), expected, atol=1e-5, rtol=1e-5)


def test_tsmax_empty_last_frame_pools_to_zero_like_max():
    tsmax = build(ARMS["tsmax"]).eval().features_extractor
    mx = build(ARMS["max"]).eval().features_extractor
    _, padded = frames()
    padded[0, -1, -20:] = 0  # nobody in the last frame
    padded[1, :, -20:] = 0  # nobody in any frame
    robot = []
    tsmax.output_layer.register_forward_hook(lambda m, i, o: robot.append(i[0]))
    mx.temporal_encoder.register_forward_hook(lambda m, i, o: robot.append(i[0]))
    with torch.no_grad():
        out = masked(tsmax)(padded.reshape(3, -1))
        masked(mx)(padded.reshape(3, -1))
    D_ = tsmax.embedding.out_features
    assert torch.equal(robot[0][:2, :D_], torch.zeros(2, D_))  # pooled people vector is exactly 0
    pos = mx.positional_encoding(torch.zeros(1, 4, D_))
    torch.testing.assert_close(robot[1][1], pos[0], atol=0, rtol=0)  # max arm: empty frames pool to 0 as well
    assert torch.isfinite(out).all()


def test_tsmax_train_and_eval_modes_agree_without_dropout():
    torch.manual_seed(3)
    policy = ARMS["tsmax"](OBS, ACT, lambda _: 1e-3, policy_config=dict(CONFIG, dropout=0.))
    encoder = policy.features_extractor
    fixed, padded = frames()
    padded[0, -1, -18:] = 0
    with torch.no_grad():
        outs = []
        for training in (True, False):
            policy.set_training_mode(training)
            outs.append((encoder(fixed), masked(encoder)(padded.reshape(3, -1)),
                         encoder(fixed), masked(encoder)(padded.reshape(3, -1))))
    for a, b, c, d in outs:  # repeated calls in one mode are bitwise equal: no randomness without dropout
        assert torch.equal(a, c) and torch.equal(b, d)
    for x, y in zip(*outs):  # not bitwise across modes: eval mode takes torch's attention fast path
        torch.testing.assert_close(x, y, atol=1e-5, rtol=1e-5)

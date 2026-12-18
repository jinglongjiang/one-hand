import numpy as np
import torch
from gymnasium.spaces import Box
from p4.prototypes.kinematic_handoff.opponents import SARLEncoder, DSRNNEncoder


def test_temporal_and_empty_people():
    torch.manual_seed(3)
    kwargs = dict(observation_space=Box(-np.inf, np.inf, shape=(132,), dtype=np.float32),
                  embed_dim=128, robot_state_dims=8, human_state_dims=5, max_human_num=5,
                  n_past=4, num_heads=2, features_dim=128, handle_pad_obs=False)
    data = torch.randn(3, 4, 33)
    sarl, dsrnn = SARLEncoder(**kwargs), DSRNNEncoder(**kwargs)
    changed = data.clone(); changed[:, 0, 8] += 10
    assert torch.equal(sarl(data.flatten(1)), sarl(changed.flatten(1)))
    assert not torch.allclose(dsrnn(data.flatten(1)), dsrnn(changed.flatten(1)))
    data[:, :, 8:].reshape(3, 4, 5, 5)[:, :, :, :2] = -1000
    assert torch.isfinite(sarl(data.flatten(1))).all()
    assert torch.isfinite(dsrnn(data.flatten(1))).all()


def test_pss_sorting_and_finite():
    from p4.prototypes.kinematic_handoff.opponents import PSSEncoder
    kwargs = dict(observation_space=Box(-np.inf, np.inf, shape=(132,), dtype=np.float32),
                  embed_dim=128, robot_state_dims=8, human_state_dims=5, max_human_num=5,
                  n_past=4, num_heads=2, features_dim=128, handle_pad_obs=False)
    encoder = PSSEncoder(**kwargs)
    robot = torch.zeros(2, 8); robot[:, 5] = 4
    humans = torch.randn(2, 5, 5)
    output = encoder.encode_raw(robot, humans)
    assert torch.isfinite(output).all()
    assert torch.allclose(output, encoder.encode_raw(robot, humans[:, [3, 1, 0, 4, 2]]), atol=1e-6)


def test_pss_reward_added_and_reset():
    import gymnasium as gym
    from types import SimpleNamespace
    from p4.prototypes.kinematic_handoff.opponents import add_pss_shaping
    class Env(gym.Env):
        def __init__(self):
            self.robot = SimpleNamespace(px=0., py=0., gx=4., gy=0.)
            self.humans = []
        def reset(self, **kwargs):
            self.robot.px = 0.
            return 0, {}
        def step(self, action):
            self.robot.px += .1
            return 0, 3., False, False, {}
    vec = SimpleNamespace(envs=[Env()])
    wrapped = add_pss_shaping(vec, 100).envs[0]
    wrapped.reset()
    assert wrapped.step(0)[1] == 3.
    _, reward, _, _, info = wrapped.step(0)
    assert np.isclose(reward, 3. + 2. * info['pss_shaping']) and info['pss_shaping'] > 0
    wrapped.reset()
    assert wrapped.step(0)[1] == 3.


def _dsrnn_kwargs(people):
    return dict(observation_space=Box(-np.inf, np.inf, shape=(4 * (8 + 5 * people),), dtype=np.float32),
                embed_dim=128, robot_state_dims=8, human_state_dims=5, max_human_num=people,
                n_past=4, num_heads=2, features_dim=128, handle_pad_obs=False)


def test_dsrnn_max_finite_actions_and_same_size():
    from p4.prototypes.kinematic_handoff.opponents import DSRNNEncoder, DSRNNMaxEncoder, DSRNNMaxPolicy
    count = lambda m: sum(p.numel() for p in m.parameters())
    assert count(DSRNNMaxEncoder(**_dsrnn_kwargs(5))) == count(DSRNNEncoder(**_dsrnn_kwargs(5)))
    config = {k: v for k, v in _dsrnn_kwargs(5).items() if k != 'observation_space'}
    config.update(dropout=0.2, last_layer_dim_pi=32, last_layer_dim_vf=32)
    policy = DSRNNMaxPolicy(_dsrnn_kwargs(5)['observation_space'], Box(-1, 1, (2,), dtype=np.float32),
                            lambda _: 1e-4, policy_config=config)
    torch.manual_seed(0)
    actions, values, log_prob = policy(torch.randn(16, 132) * 5)
    assert torch.isfinite(actions).all() and torch.isfinite(values).all() and torch.isfinite(log_prob).all()


def test_dsrnn_max_mask_across_people_counts():
    from p4.prototypes.kinematic_handoff.opponents import DSRNNMaxEncoder
    torch.manual_seed(1)
    enc = DSRNNMaxEncoder(**_dsrnn_kwargs(20)).eval()
    joint = torch.randn(2, 4, 20, 10)
    joint[..., 0] = joint[..., 0].abs()
    absent = torch.zeros(20, dtype=torch.bool); absent[[2, 7, 11, 12, 19]] = True
    joint[:, -1, absent, 0] = 1000.  # absent in the last frame, as padded slots are
    with torch.no_grad():
        out = enc.encode(joint)
        # absent slots never enter: changing them, or dropping them (fewer people), leaves the output unchanged
        other = joint.clone(); other[:, :, absent, 1:] = torch.randn_like(other[:, :, absent, 1:]) * 50
        assert torch.allclose(out, enc.encode(other), atol=1e-6)
        assert torch.allclose(out, enc.encode(joint[:, :, ~absent]), atol=1e-6)
        # 5 vs 15 valid people both go through the same max; manual max over the valid edges matches
        b, n, h, _ = joint.shape
        edge = enc.edge(joint.permute(0, 2, 1, 3).reshape(b * h, n, 10))[1][-1].reshape(b, h, -1)
        node = enc.node(joint[:, :, 0, -5:])[1][-1]
        assert torch.allclose(out, enc.out(torch.cat((node, edge[:, ~absent].max(1).values), -1)), atol=1e-6)
        # nobody valid in the last frame pools to 0
        empty = joint.clone(); empty[:, -1, :, 0] = 1000.
        node = enc.node(empty[:, :, 0, -5:])[1][-1]
        assert torch.allclose(enc.encode(empty), enc.out(torch.cat((node, torch.zeros_like(node)), -1)), atol=1e-6)
        assert torch.isfinite(enc.encode(empty)).all()


def test_dsrnn_attnmax_pools_weighted_edges_and_trains_attention():
    from p4.prototypes.kinematic_handoff.opponents import DSRNNEncoder, DSRNNAttnMaxEncoder
    count = lambda m: sum(p.numel() for p in m.parameters())
    torch.manual_seed(2)
    enc = DSRNNAttnMaxEncoder(**_dsrnn_kwargs(20)).eval()
    assert count(enc) == count(DSRNNEncoder(**_dsrnn_kwargs(20)))
    joint = torch.randn(3, 4, 20, 10)
    joint[..., 0] = joint[..., 0].abs()
    absent = torch.zeros(20, dtype=torch.bool); absent[[1, 5, 9, 13, 17, 18]] = True
    joint[:, -1, absent, 0] = 1000.
    out = enc.encode(joint)
    with torch.no_grad():
        # manual: same DS-RNN softmax weights over the valid people, per-channel max of w_i h_i
        b, n, h, _ = joint.shape
        edge = enc.edge(joint.permute(0, 2, 1, 3).reshape(b * h, n, 10))[1][-1].reshape(b, h, -1)[:, ~absent]
        node = enc.node(joint[:, :, 0, -5:])[1][-1]
        w = torch.softmax((enc.key(edge) * enc.query(node).unsqueeze(1)).sum(-1) / 16., -1)
        assert torch.allclose(out, enc.out(torch.cat((node, (edge * w.unsqueeze(-1)).max(1).values), -1)), atol=1e-6)
        assert torch.allclose(out, enc.encode(joint[:, :, ~absent]), atol=1e-6)  # fewer people, same output
        empty = joint.clone(); empty[:, -1, :, 0] = 1000.
        assert torch.allclose(enc.encode(empty), enc.out(torch.cat((node, torch.zeros_like(node)), -1)), atol=1e-6)
    out.sum().backward()
    for name in ('query', 'key', 'edge', 'node', 'out'):
        grads = [p.grad for p in getattr(enc, name).parameters()]
        assert all(g is not None and g.abs().sum() > 0 for g in grads), name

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


def test_pss_terminal_zero_and_anneal():
    import gymnasium as gym
    from types import SimpleNamespace
    from p4.prototypes.kinematic_handoff.opponents import add_pss_shaping, PSS_SCALE
    class Env(gym.Env):
        def __init__(self):
            self.robot = SimpleNamespace(px=0., py=0., gx=4., gy=0., radius=.3)
            self.humans, self.t = [SimpleNamespace(px=0., py=.8, radius=.3)], 0
        def reset(self, **kwargs):
            self.robot.px, self.t = 0., 0
            return 0, {}
        def step(self, action):
            self.robot.px += .1; self.t += 1
            return 0, 0., self.t == 3, False, {}
    stats = {}
    wrapped = add_pss_shaping(SimpleNamespace(envs=[Env()]), 2, stats).envs[0]
    wrapped.reset(); wrapped.step(0)
    _, _, _, _, info = wrapped.step(0)   # gap .2 at px .1 -> no social; plain progress step
    assert np.isclose(info['pss_shaping'], PSS_SCALE * (.99 * -1.5 * 3.8 + 1.5 * 3.9))
    _, _, done, _, info = wrapped.step(0)  # done step: shaping 0, as in the original
    assert done and info['pss_shaping'] == 0. and info['pss_beta'] == 2.
    assert stats['steps'] == 3 and stats['terminal'] == 1
    wrapped.reset(); wrapped.step(0)
    assert wrapped.step(0)[4]['pss_beta'] == 2. - min(1., (1 / 2 - .6) / .4 if 1 / 2 > .6 else 0.)
    wrapped.step(0); wrapped.reset()
    assert wrapped.step(0)[4]['pss_beta'] == 1.  # two episodes done of a two-episode budget

import json
import numpy as np
import torch
import gymnasium as gym
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv

from p4.prototypes.kinematic_handoff.future import FutureLearnPolicy
from p4.prototypes.kinematic_handoff.future_training import FutureLoggedPPO, FutureKinematicRL
from test_kinematic_pooling import CONFIG, frames


class TrajectoryEnv(gym.Env):
    def __init__(self):
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, shape=(132,), dtype=np.float32)
        self.action_space = gym.spaces.Box(-1, 1, shape=(2,), dtype=np.float32)
        self.t = 0

    def observation(self):
        frame = np.zeros(33, dtype=np.float32)
        frame[1], frame[5], frame[6], frame[7] = -4, 0, 4, .3
        people = frame[8:].reshape(5, 5)
        people[:, 0] = np.arange(5) + 1 + .1*self.t
        people[:, 1], people[:, 2], people[:, 4] = 1, .4, .3
        return np.tile(frame, 4)

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed); self.t = 0
        return self.observation(), {}

    def step(self, action):
        self.t += 1
        return self.observation(), float(np.sin(self.t)), False, self.t >= 20, {}


def test_real_ppo_update_uses_rollout_labels(tmp_path):
    env = DummyVecEnv([TrajectoryEnv, TrajectoryEnv])
    model = PPO(FutureLearnPolicy, env, policy_kwargs={'policy_config':dict(CONFIG)},
                n_steps=16, batch_size=8, n_epochs=1, device='cpu')
    model.__class__ = FutureLoggedPPO
    model.metric_path = str(tmp_path/'updates.jsonl')
    before = model.policy.features_extractor.future_head.weight.detach().clone()
    model.learn(total_timesteps=32)
    after = model.policy.features_extractor.future_head.weight.detach()
    row = json.loads((tmp_path/'updates.jsonl').read_text().strip())
    assert not torch.equal(before, after)
    assert np.isfinite(row['future_loss']) and row['future_loss'] > 0
    env.close()


def test_bc_kl_update_uses_expert_future_labels():
    fixed, _ = frames()
    env = DummyVecEnv([TrajectoryEnv])
    model = PPO(FutureLearnPolicy, env, policy_kwargs={'policy_config':dict(CONFIG)},
                n_steps=8, batch_size=8, n_epochs=1, device='cpu')
    rl = FutureKinematicRL(); rl.model = model; rl.device = torch.device('cpu')
    obs = fixed[:3].detach().clone()
    rows = obs.numpy().astype(np.float32)
    rl.future_index = {row.tobytes():i for i,row in enumerate(rows)}
    rl.future_targets = np.ones((3, 12, 5, 2), dtype=np.float32)
    rl.future_mask = np.ones((3, 12), dtype=bool)
    before = model.policy.features_extractor.future_head.weight.detach().clone()
    targets = (torch.zeros(3, 2), torch.ones(3, 2), torch.zeros(3, 1))
    rl.kl_learning(obs, targets, torch.nn.MSELoss(), torch.optim.Adam(model.policy.parameters(), lr=.001))
    assert not torch.equal(before, model.policy.features_extractor.future_head.weight.detach())
    env.close()

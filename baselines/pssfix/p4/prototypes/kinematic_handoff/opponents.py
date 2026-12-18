"""SARL and DS-RNN core encoders for the common four-frame training pipeline."""
import torch
from torch import nn
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor
from stable_baselines3.common.policies import ActorCriticPolicy
from crowd_nav.algorithms.kinematicrl.gated_transformer import SpatialTemporalEncoder, KinematicRLPolicy


class OpponentEncoder(SpatialTemporalEncoder):
    def __init__(self, observation_space, embed_dim, robot_state_dims, human_state_dims,
                 max_human_num, n_past, num_heads, features_dim, handle_pad_obs, dropout=0.2):
        BaseFeaturesExtractor.__init__(self, observation_space, features_dim)
        if handle_pad_obs:
            raise ValueError('Training requires the fixed-person observation')
        self.n_past, self.max_human_num = n_past, max_human_num
        self.raw_robot_state_dims, self.raw_human_state_dims = robot_state_dims, human_state_dims
        self.polar_robot_state_dims = 5
        self.make_network(embed_dim, features_dim)

    def forward(self, obs):
        joint = self._reshape_obs_fixed_human(obs)
        return self.encode(joint)


class SARLEncoder(OpponentEncoder):
    pooling = 'sarl'
    def make_network(self, d, features_dim):
        d = 400
        self.pair = nn.Sequential(nn.Linear(10, d), nn.ReLU(), nn.Linear(d, d), nn.ReLU())
        self.score = nn.Sequential(nn.Linear(2*d, d), nn.ReLU(), nn.Linear(d, 1))
        self.out = nn.Sequential(nn.Linear(d+5, features_dim), nn.ReLU())

    def encode(self, joint):
        current = joint[:, -1]
        valid = current[..., 0] < 100
        pair = self.pair(current)
        mean = (pair * valid.unsqueeze(-1)).sum(1, keepdim=True) / valid.sum(1, keepdim=True).clamp(min=1).unsqueeze(-1)
        scores = self.score(torch.cat((pair, mean.expand_as(pair)), -1)).squeeze(-1)
        weights = torch.softmax(scores.masked_fill(~valid, -1e9), -1) * valid
        context = (pair * weights.unsqueeze(-1)).sum(1)
        return self.out(torch.cat((current[:, 0, -5:], context), -1))


class DSRNNEncoder(OpponentEncoder):
    pooling = 'dsrnn'
    def make_network(self, d, features_dim):
        d = 256
        self.edge = nn.GRU(10, d, batch_first=True)
        self.node = nn.GRU(5, d, batch_first=True)
        self.query = nn.Linear(d, d)
        self.key = nn.Linear(d, d)
        self.out = nn.Sequential(nn.Linear(2*d, features_dim), nn.ReLU())

    def encode(self, joint):
        b, n, h, _ = joint.shape
        edge = self.edge(joint.permute(0, 2, 1, 3).reshape(b*h, n, 10))[1][-1].reshape(b, h, -1)
        node = self.node(joint[:, :, 0, -5:])[1][-1]
        valid = joint[:, -1, :, 0] < 100
        scores = (self.key(edge) * self.query(node).unsqueeze(1)).sum(-1) / edge.shape[-1]**0.5
        weights = torch.softmax(scores.masked_fill(~valid, -1e9), -1) * valid
        return self.out(torch.cat((node, (edge * weights.unsqueeze(-1)).sum(1)), -1))


class OpponentPolicy(KinematicRLPolicy):
    def __init__(self, *args, **kwargs):
        configs = self.configure(kwargs.pop("policy_config"))
        ActorCriticPolicy.__init__(self, *args, **kwargs, features_extractor_class=self.encoder_class,
                                   features_extractor_kwargs=configs)


class SARLPolicy(OpponentPolicy):
    encoder_class = SARLEncoder


class DSRNNPolicy(OpponentPolicy):
    encoder_class = DSRNNEncoder


class PSSEncoder(OpponentEncoder):
    pooling = 'pss'
    def make_network(self, d, features_dim):
        self.net = nn.Sequential(nn.Linear(37, 512), nn.ReLU(), nn.Linear(512, 512), nn.ReLU(),
                                 nn.Linear(512, features_dim), nn.ReLU())

    def forward(self, obs):
        frame = obs.reshape(obs.shape[0], self.n_past, -1)[:, -1]
        robot, people = frame[:, :8], frame[:, 8:].reshape(obs.shape[0], self.max_human_num, 5)
        return self.encode_raw(robot, people)

    def encode_raw(self, robot, people, valid=None):
        pos = people[..., :2] - robot[:, None, :2]
        velocity = torch.stack((robot[:, 3] * torch.cos(robot[:, 2]), robot[:, 3] * torch.sin(robot[:, 2])), -1)
        relvel = people[..., 2:4] - velocity[:, None, :]
        dist = torch.linalg.vector_norm(pos, dim=-1)
        if valid is None:
            valid = dist < 100
        ranked = dist.masked_fill(~valid, float('inf')).argsort(dim=1)
        # Always five nearest slots, even when more people are visible at evaluation.
        idx = ranked[:, :5]
        slot_pos = pos.gather(1, idx.unsqueeze(-1).expand(-1, -1, 2)).clamp(-10, 10)
        slot_vel = relvel.gather(1, idx.unsqueeze(-1).expand(-1, -1, 2)).clamp(-5, 5)
        slot_valid = valid.gather(1, idx)
        slots = torch.cat((torch.where(slot_valid.unsqueeze(-1), slot_pos, 10.),
                           torch.where(slot_valid.unsqueeze(-1), slot_vel, 0.)), -1).flatten(1)
        # Same ego input as the SARL arm: the parent's polar robot state (d_g, theta_g, v, w, theta).
        ego = self.transform_to_polar(robot, people)[0]
        force = (-pos / dist.clamp(min=1e-6).unsqueeze(-1) *
                 (2 * torch.exp(((0.3-dist)/0.5).clamp(-50, 50)) * (valid & (dist < 2) & (dist > 1e-6))).unsqueeze(-1)).sum(1)
        force_norm = torch.linalg.vector_norm(force, dim=-1)
        speed = torch.linalg.vector_norm(velocity, dim=-1)
        align = (force * velocity).sum(-1) / (force_norm * speed).clamp(min=1e-6)
        nearest = dist.masked_fill(~valid, float('inf')).sort(dim=1).values[:, :3]
        nearest = torch.where(torch.isfinite(nearest), nearest, 10.)
        inv = (1 / (nearest + .1)).clamp(0, 10)
        counts = torch.stack([((dist < radius) & valid).sum(-1) / 24 for radius in (.3, .5, 1.)], -1).clamp(0, 1)
        near = (dist < 1.5) & valid
        mean_vel = ((relvel * near.unsqueeze(-1)).sum(1) / near.sum(1, keepdim=True).clamp(min=1)).clamp(-5, 5)
        stats = torch.cat((torch.log1p(force_norm).clamp(0,10)[:,None], align.clamp(-1,1)[:,None],
                           inv[:, :1], inv, counts, (valid.sum(1,keepdim=True)/24).clamp(0,1), mean_vel), -1)
        return self.net(torch.cat((ego, slots, stats), -1))


class PSSPolicy(OpponentPolicy):
    encoder_class = PSSEncoder


# Original PSS_Social: progress 1.5*d, circle start-goal 2.0, goal reward 10 -> r = 1.5*2/10 = 0.3.
# Here goal reward 1.0, fixed start-goal 8.0 -> progress weight 0.3*1/8 = 0.0375 = 1.5*PSS_SCALE;
# social weights and the +-5 clip scale by the same factor.
PSS_SCALE = .3 * 1. / 8. / 1.5


def pss_phi(raw):
    """Return (Phi, goal term). Original zones 0.3/0.5 m are centre distances between 0.15 m agents
    (pss-shaping-reference.py:207, pss-env-reference.py:1186-1204), i.e. surface gaps 0.0/0.2 m here."""
    import numpy as np
    robot = raw.robot
    gap = np.array([np.hypot(h.px-robot.px, h.py-robot.py) - h.radius - robot.radius for h in raw.humans])
    intimate = np.sum(5. * np.exp(np.clip((0.-gap[gap < 0.])/.1, -50, 50)))
    personal = np.sum(2. * (.2-gap[(gap >= 0.) & (gap < .2)]))
    scale = 1. / max(1., float(np.sum(gap < .7)) / 3.)
    goal = 1.5*np.hypot(robot.px-robot.gx, robot.py-robot.gy)
    return PSS_SCALE*(-goal - scale*(8.*intimate + 1.2*personal)), PSS_SCALE*goal


def add_pss_shaping(venv, episodes, stats=None):
    """beta 2 -> 1 over the last 40% of the PPO episode budget; stats accumulates per-step sums for logging."""
    import gymnasium as gym
    import numpy as np
    clock = [0]  # completed episodes over all environments
    stats = {} if stats is None else stats
    class Shape(gym.Wrapper):
        def reset(self, **kwargs):
            obs, info = self.env.reset(**kwargs)
            self.previous = None
            return obs, info
        def step(self, action):
            obs, reward, terminated, truncated, info = self.env.step(action)
            phi, goal = pss_phi(self.unwrapped)
            if self.previous is None:
                extra = 0.
            elif terminated or truncated:  # original: done -> 0 (pss-shaping-reference.py:275-277, 320)
                extra = 0.
            else:
                extra = float(np.clip(.99*phi-self.previous, -5.*PSS_SCALE, 5.*PSS_SCALE))
            self.previous = phi
            beta = 2. - min(1., max(0., (clock[0]/episodes-.6)/.4))
            clock[0] += bool(terminated or truncated)
            for key, value in (('steps', 1.), ('extrinsic', reward), ('shaping', beta*extra), ('beta', beta),
                               ('social_active', float(-phi > goal)),
                               ('terminal_refund', beta*extra if terminated else 0.), ('terminal', float(terminated))):
                stats[key] = stats.get(key, 0.) + float(value)
            info['pss_extrinsic'], info['pss_shaping'], info['pss_beta'] = float(reward), extra, beta
            return obs, float(reward) + beta*extra, terminated, truncated, info
    venv.envs = [Shape(env) for env in venv.envs]
    return venv

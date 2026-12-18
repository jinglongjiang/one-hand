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

    def pool(self, pair, scores, valid):
        weights = torch.softmax(scores.masked_fill(~valid, -1e9), -1) * valid
        return (pair * weights.unsqueeze(-1)).sum(1)

    def encode(self, joint):
        current = joint[:, -1]
        valid = current[..., 0] < 100
        pair = self.pair(current)
        mean = (pair * valid.unsqueeze(-1)).sum(1, keepdim=True) / valid.sum(1, keepdim=True).clamp(min=1).unsqueeze(-1)
        scores = self.score(torch.cat((pair, mean.expand_as(pair)), -1)).squeeze(-1)
        context = self.pool(pair, scores, valid)
        return self.out(torch.cat((current[:, 0, -5:], context), -1))


class SARLGMaxEncoder(SARLEncoder):
    pooling = 'sarl_gmax'

    def pool(self, pair, scores, valid):
        from .pooling import masked_max
        return masked_max(torch.sigmoid(scores).unsqueeze(-1) * pair, valid)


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


class SARLGMaxPolicy(OpponentPolicy):
    encoder_class = SARLGMaxEncoder


class DSRNNPolicy(OpponentPolicy):
    encoder_class = DSRNNEncoder

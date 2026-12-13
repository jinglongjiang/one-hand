"""P4 direction D: masked max pooling over people in the KinematicRL spatial encoder.

The upstream encoder (third_party, kept byte-identical) mean-pools the spatial-attention outputs.
This variant takes the per-channel max over valid people instead; nothing else changes, and the
max version has exactly the same parameters, so construction consumes the same RNG stream.
"""

import importlib

import torch
from stable_baselines3.common.policies import ActorCriticPolicy

from crowd_nav.algorithms.kinematicrl.gated_transformer import KinematicRLPolicy, SpatialTemporalEncoder


def masked_max(features, mask):
    """(B, h, f) features, (B, h) bool mask (True = valid) -> (B, f); rows with no valid slot pool to 0."""
    pooled = features.masked_fill(~mask.unsqueeze(-1), float("-inf")).max(dim=1).values
    return torch.where(mask.any(dim=1, keepdim=True), pooled, torch.zeros_like(pooled))


class MaxPoolEncoder(SpatialTemporalEncoder):
    pooling = "max"

    def _masked_mean_pooling(self, features, mask):
        # upstream forward_varying_humans calls this name; the override makes that path max-pool too
        return masked_max(features, mask)

    def forward_fixed_human(self, obs):
        # upstream forward_fixed_human with .mean(dim=1) replaced by .max(dim=1)
        obs = self._reshape_obs_fixed_human(obs)
        b, n, h, f_in = obs.shape
        robot_states = obs[:, -1, 0, -self.polar_robot_state_dims :]
        obs = obs.view(b * n, h, f_in)
        embedded = self.embedding(obs)
        spatial_features = self.spatial_encoder(embedded)
        spatial_features = spatial_features.max(dim=1).values.view(b, n, -1)
        temporal_input = self.positional_encoding(spatial_features)
        temporal_causal_mask = torch.triu(torch.ones((n, n), device=obs.device), diagonal=1).bool()
        temporal_features = self.temporal_encoder(temporal_input, attn_mask=temporal_causal_mask)
        temporal_features = temporal_features[:, -1, :]
        return self.output_layer(torch.cat([temporal_features, robot_states], dim=-1))


class MaxPoolPolicy(KinematicRLPolicy):
    def __init__(self, *args, **kwargs):
        configs = self.configure(kwargs.pop("policy_config"))
        ActorCriticPolicy.__init__(self, *args, **kwargs, features_extractor_class=MaxPoolEncoder,
                                   features_extractor_kwargs=configs)


POLICIES = {"mean": KinematicRLPolicy, "max": MaxPoolPolicy}


def pooling_of(encoder):
    return getattr(encoder, "pooling", "mean")


def use_pooling(name):
    """Make the native KinematicRL.setup_training build the policy class for this pooling."""
    importlib.import_module("crowd_nav.algorithms.kinematicrl.kinematicRL").KinematicRLPolicy = POLICIES[name]

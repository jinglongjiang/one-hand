import torch as th
import torch.nn as nn
from copy import deepcopy
from stable_baselines3.common.policies import ActorCriticPolicy
from stable_baselines3.common.torch_layers import BaseFeaturesExtractor

from crowd_nav.modules import SinusoidalPositionalEncoding, BaseActorCriticNet, UnbiasedResidualGatingBlock


class SpatialTemporalEncoder(BaseFeaturesExtractor):
    def __init__(
        self,
        observation_space,
        embed_dim,
        robot_state_dims,
        human_state_dims,
        max_human_num,
        n_past,
        num_heads,
        features_dim,
        handle_pad_obs,
        dropout=0.2,
    ):
        super(SpatialTemporalEncoder, self).__init__(observation_space, features_dim)
        self.n_past = n_past
        self.raw_robot_state_dims = robot_state_dims
        self.polar_robot_state_dims = 5
        self.raw_human_state_dims = human_state_dims
        self.polar_human_state_dims = 5

        self.max_human_num = max_human_num
        self.num_heads = num_heads
        self.embedding = nn.Linear(self.polar_robot_state_dims + self.polar_human_state_dims, embed_dim)

        self.spatial_encoder = UnbiasedResidualGatingBlock(embed_dim=embed_dim, num_heads=num_heads, dropout=dropout)
        self.temporal_encoder = UnbiasedResidualGatingBlock(embed_dim=embed_dim, num_heads=num_heads, dropout=dropout)

        self.positional_encoding = SinusoidalPositionalEncoding(features=embed_dim)
        self.output_layer = nn.Linear(embed_dim + self.polar_robot_state_dims, features_dim)

        self.forward_method = self.forward_varying_humans if handle_pad_obs else self.forward_fixed_human

    @staticmethod
    def transform_to_polar(robot_state: th.Tensor, human_state: th.Tensor) -> tuple[th.Tensor, th.Tensor]:
        """
        Transforms Cartesian states into ego-centric polar states.
        Robot raw state: (px, py, theta, vx, vy, gx, gy, radius)
        Human raw state: (px, py, vx, vy, radius)
        """
        # Unpack robot state
        r_px, r_py, r_theta = robot_state[..., 0], robot_state[..., 1], robot_state[..., 2]
        r_vx, r_vy = robot_state[..., 3], robot_state[..., 4]
        r_gx, r_gy = robot_state[..., 5], robot_state[..., 6]
        r_rad = robot_state[..., 7]

        # Unpack human state
        h_px, h_py = human_state[..., 0], human_state[..., 1]
        h_vx, h_vy = human_state[..., 2], human_state[..., 3]
        h_rad = human_state[..., 4]

        # --- 1. Robot Polar State ---
        # Distance and angle to goal
        dx_g = r_gx - r_px
        dy_g = r_gy - r_py
        dg = th.hypot(dx_g, dy_g)
        theta_g = th.atan2(dy_g, dx_g) - r_theta
        theta_g = th.atan2(th.sin(theta_g), th.cos(theta_g))

        # Robot speed and velocity heading
        v = r_vx
        w = r_vy
        theta_vr = th.zeros_like(r_theta)

        # New Robot State Shape: (..., 5) -> (d_g, theta_g, v_r, theta_vr, 0)
        polar_robot_state = th.stack([dg, theta_g, v, w, theta_vr], dim=-1)

        # --- 2. Human Polar State ---
        # Expand robot coordinates to broadcast across the human dimension
        r_px_exp = r_px.unsqueeze(-1)
        r_py_exp = r_py.unsqueeze(-1)
        r_theta_exp = r_theta.unsqueeze(-1)
        r_rad_exp = r_rad.unsqueeze(-1)

        # Distance and angle to humans
        dx_h = h_px - r_px_exp
        dy_h = h_py - r_py_exp
        dh = th.hypot(dx_h, dy_h)
        theta_h = th.atan2(dy_h, dx_h) - r_theta_exp
        theta_h = th.atan2(th.sin(theta_h), th.cos(theta_h))

        # Human speed and velocity heading
        vh = th.hypot(h_vx, h_vy)
        theta_vh = th.atan2(h_vy, h_vx) - r_theta_exp
        theta_vh = th.atan2(th.sin(theta_vh), th.cos(theta_vh))
        theta_vh = th.where(vh == 0, th.zeros_like(theta_vh), theta_vh)

        # Sum of human and robot radius
        new_h_rad = h_rad + r_rad_exp

        # New Human State Shape: (..., h, 5) -> (d_h, theta_h, v_h, theta_vh, new_h_rad)
        polar_human_state = th.stack([dh, theta_h, vh, theta_vh, new_h_rad], dim=-1)

        return polar_robot_state, polar_human_state

    def forward(self, obs):
        return self.forward_method(obs)

    def _reshape_obs_varying_humans(self, raw_obs) -> tuple[th.Tensor, th.Tensor]:
        b = raw_obs.shape[0]
        h, n = self.max_human_num, self.n_past
        obs = raw_obs.view((b, n, -1))
        human_mask = obs[..., -h:].bool()
        states = obs[..., :-h]
        prefix_dims = states.shape[:-1]
        expand_dims = len(prefix_dims) * [-1] + [h, -1]
        robot_state = states[..., : self.raw_robot_state_dims]
        human_state = states[..., self.raw_robot_state_dims :].view(prefix_dims + (h, -1))

        # Apply Transformation
        polar_robot_state, polar_human_state = self.transform_to_polar(robot_state, human_state)
        joint_states = th.cat([polar_human_state, polar_robot_state[..., None, :].expand(expand_dims)], dim=-1)

        masked_joint_states = joint_states.view(b * n, h, -1) * human_mask.reshape(b * n, h, 1)
        return masked_joint_states.view(b, n, h, -1), human_mask

    def _masked_mean_pooling(self, features: th.Tensor, mask: th.Tensor) -> th.Tensor:
        # here `True` in mask indicates valid entries
        # features shape (b * n, h, f), mask (b * n, h)
        features = features * mask.unsqueeze(-1)
        valid_features = features.sum(dim=1)
        valid_count = mask.sum(dim=1, keepdim=True)
        return valid_features / valid_count  # (b * n, f)

    def forward_varying_humans(self, obs: th.Tensor):
        """
        Forward with varying number of humans

        :param th.Tensor obs: input observation (batch_size, n_past * raw_obs),
            where raw_obs contains robot_state_dims + #humans * human_state_dims + (human_mask)
        """
        obs, human_mask = self._reshape_obs_varying_humans(obs)  # (b, n, h, f) (b, n, h)
        b, n, h, f_in = obs.shape
        robot_states = obs[:, -1, 0, -self.polar_robot_state_dims :]
        obs = obs.view(b * n, h, f_in)  # spatial encoder first
        embedded = self.embedding(obs)
        human_mask = human_mask.view(b * n, h)
        spatial_features: th.Tensor = self.spatial_encoder(embedded, key_padding_mask=~human_mask)
        # after spatial encoder, padding entries are zeroed out
        spatial_output = self._masked_mean_pooling(spatial_features, human_mask).view(b, n, -1)
        temporal_input = self.positional_encoding(spatial_output.view(b, n, -1))
        temporal_causal_mask = th.triu(th.ones((n, n), device=obs.device), diagonal=1).bool()
        temporal_features = self.temporal_encoder(temporal_input, attn_mask=temporal_causal_mask)  # shape (b, n, f)
        # after attention, last timestep attended to all prior timesteps
        temporal_features = temporal_features[:, -1, :]  # (b, f)
        out_features = th.cat([temporal_features, robot_states], dim=-1)
        x = self.output_layer(out_features)  # (bz, features_dim)
        return x

    def _reshape_obs_fixed_human(self, raw_obs) -> th.Tensor:
        b = raw_obs.shape[0]
        obs = raw_obs.view((b, self.n_past, -1))
        prefix_dims = obs.shape[:-1]
        expand_dims = len(prefix_dims) * [-1] + [self.max_human_num, -1]
        robot_state = obs[..., : self.raw_robot_state_dims]
        human_state = obs[..., self.raw_robot_state_dims :].view(prefix_dims + (self.max_human_num, -1))

        # Apply Transformation
        polar_robot_state, polar_human_state = self.transform_to_polar(robot_state, human_state)
        joint_states = th.cat([polar_human_state, polar_robot_state[..., None, :].expand(expand_dims)], dim=-1)

        return joint_states

    def forward_fixed_human(self, obs):
        obs = self._reshape_obs_fixed_human(obs)
        b, n, h, f_in = obs.shape
        robot_states = obs[:, -1, 0, -self.polar_robot_state_dims :]
        obs = obs.view(b * n, h, f_in)
        embedded = self.embedding(obs)
        spatial_features: th.Tensor = self.spatial_encoder(embedded)
        spatial_features = spatial_features.mean(dim=1).view(b, n, -1)
        temporal_input = self.positional_encoding(spatial_features)
        temporal_causal_mask = th.triu(
            th.ones((n, n), device=obs.device), diagonal=1
        ).bool()  # automatically apply over batch
        temporal_features = self.temporal_encoder(temporal_input, attn_mask=temporal_causal_mask)  # shape (b, n, f)
        temporal_features = temporal_features[:, -1, :]
        out_features = th.cat([temporal_features, robot_states], dim=-1)
        x = self.output_layer(out_features)
        return x


class KinematicRLPolicy(ActorCriticPolicy):
    def __init__(self, *args, **kwargs):
        configs = self.configure(kwargs.pop("policy_config"))
        super().__init__(
            *args, **kwargs, features_extractor_class=SpatialTemporalEncoder, features_extractor_kwargs=configs
        )

    def configure(self, policy_config: dict) -> dict:
        configs = deepcopy(policy_config)
        self.last_layer_dim_pi = configs.pop("last_layer_dim_pi", 32)
        self.last_layer_dim_vf = configs.pop("last_layer_dim_vf", 32)
        return configs

    def _build_mlp_extractor(self) -> None:
        self.mlp_extractor = BaseActorCriticNet(
            self.features_dim, last_layer_dim_pi=self.last_layer_dim_pi, last_layer_dim_vf=self.last_layer_dim_vf
        )

    def __str__(self):
        return "KinematicRLPolicy"

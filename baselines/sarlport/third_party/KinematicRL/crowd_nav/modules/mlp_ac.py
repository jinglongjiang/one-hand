import torch as th
import torch.nn as nn

from ..utils.utils import build_mlp


class BaseActorCriticNet(nn.Module):
    """
    Custom network for policy and value function.
    It receives as input the features extracted by the features extractor.

    :param feature_dim: dimension of the features extracted with the features_extractor
    :param int last_layer_dim_pi: number of units for the last layer of the policy network
    :param int last_layer_dim_vf: number of units for the last layer of the value network
    """

    def __init__(
        self,
        feature_dim: int,
        last_layer_dim_pi: int = 32,
        last_layer_dim_vf: int = 32,
    ):
        super().__init__()

        # Save output dimensions, used to create the distributions
        self.latent_dim_pi = last_layer_dim_pi
        self.latent_dim_vf = last_layer_dim_vf

        layer_shape = [feature_dim, 64, last_layer_dim_pi]
        self.policy_net = build_mlp(layer_shape, activation=nn.ReLU, output_activation=nn.ReLU)
        layer_shape = [feature_dim, 64, last_layer_dim_vf]
        self.value_net = build_mlp(layer_shape, activation=nn.ReLU, output_activation=nn.ReLU)

    def forward(self, features: th.Tensor):
        """
        :return: (th.Tensor, th.Tensor) latent_policy, latent_value of the specified network.
            If all layers are shared, then ``latent_policy == latent_value``
        """
        return self.forward_actor(features), self.forward_critic(features)

    def forward_actor(self, features: th.Tensor) -> th.Tensor:
        return self.policy_net(features)

    def forward_critic(self, features: th.Tensor) -> th.Tensor:
        return self.value_net(features)

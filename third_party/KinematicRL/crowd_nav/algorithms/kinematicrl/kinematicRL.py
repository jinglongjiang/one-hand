import torch
import numpy as np
import torch.nn as nn
import gymnasium as gym
from typing import Union, Tuple
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env.base_vec_env import VecEnv
from stable_baselines3.common.callbacks import StopTrainingOnMaxEpisodes

from crowd_nav.utils.schedule import schedule
from .gated_transformer import KinematicRLPolicy
from crowd_nav.utils.callbacks import EvalCallback
from crowd_nav.utils.utils import kl_diag_gaussians


class KinematicRL:
    def __init__(self):
        self.env = None
        self.model = None

    def setup_training(
        self,
        env: Union[gym.Env, VecEnv],
        policy_config,
        n_episodes: int,
        device,
        learning_rate: float = 0.0003,
        batch_size: int = 128,
        verbose: int = 1,
    ):
        self.env = env
        self.num_envs = env.num_envs
        self.n_episodes = n_episodes
        self.model = PPO(
            policy=KinematicRLPolicy,
            policy_kwargs=dict(policy_config=policy_config),
            env=self.env,
            n_steps=256 * env.num_envs,  # factor of n_envs * batch_size
            ent_coef=0.01,
            learning_rate=schedule(warmup_ratio=0.0, max_lr=learning_rate, min_lr=1e-6),
            batch_size=batch_size,
            verbose=verbose,
        )
        episode_each = int(n_episodes / self.env.num_envs)
        self.log_interval = episode_each
        self.device = device
        self.time_step = env.get_attr("time_step")[0]  # conversion frequency, aligns with env timestep
        self.time_limit = env.get_attr("time_limit")[0]

    def learn(self, best_model_save_dir: str, eval_env: gym.Env):
        total_timesteps = int(self.n_episodes * self.time_limit / self.time_step)  # upperbound for timesteps
        eval_freq = total_timesteps / 20
        eval_freq = int(eval_freq // self.num_envs * self.num_envs)
        # since max episode is restricted, we set total_timesteps to be a large number
        self.model.learn(
            total_timesteps,
            callback=[
                StopTrainingOnMaxEpisodes(max_episodes=int(self.n_episodes / self.env.num_envs), verbose=0),
                EvalCallback(
                    eval_env=eval_env,
                    eval_freq=eval_freq,
                    best_model_save_dir=best_model_save_dir,
                ),
            ],
            log_interval=int(self.log_interval),
            progress_bar=True,
        )

    def predict(self, obs, deterministic: bool):
        return self.model.predict(obs, deterministic=deterministic)

    def save(self, save_model_path):
        self.model.save(save_model_path)

    def load(self, imitation_model_path):
        """load imitation model and continue rl training, using `set_parameters()` instead of `load()`"""
        self.model.set_parameters(imitation_model_path)

    def forward(
        self,
        obs: torch.Tensor,
        deterministic: bool,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward propagation of Actor-Critic Networks (PPO)

        :param torch.Tensor obs: observations, with gradient tracking
        :param bool deterministic: whether to output deterministic actions,
            should be False when doing imitation learning
        :return action: action predicted by the model
        :return value: value predicted by the model
        """
        model = self.model.policy.to(self.device)
        action, value, _ = model(obs, deterministic)
        return action, value

    @classmethod
    def get_action_distribution(
        cls, *curr, model: PPO, obs: torch.Tensor, order: int, time_step: float
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Mean and std of output diagonal gaussian

        :param model: <class PPO>, loaded model
        :param obs: current observation, currently dont accept batch input
        :param order: order of actions for the distribution
        """
        policy = model.policy
        policy.set_training_mode(False)
        obs = torch.tensor(obs[None, :]).to(policy.device)
        with torch.no_grad():
            features = policy.extract_features(obs)
            latent_pi, _ = policy.mlp_extractor(features)
            mean = policy.action_net(latent_pi).squeeze(0).cpu().numpy()  # (2,)
            std = policy.log_std.exp().cpu().numpy()  # (2,)
        if 1 == int(order):
            mean = mean * time_step + curr
            std = std * time_step
        return mean, std

    def imitation_learning(
        self,
        obs: torch.Tensor,
        deterministic: bool,
        targets: tuple,
        criterion: nn.MSELoss,
        optimizer: torch.optim.Optimizer,
        vf_coef: float = 0.5,
    ) -> float:
        """
        Imitation learning (bc or dagger) with standard MSE

        :param list[torch.optim.Optimizer] optimizer: can be a list of optimizers,
            index 0 being actor, index 1 being critic
        :param vf_coef: weight of critic loss
        :return loss: loss of training procedure
        """
        obs = obs.to(self.device)
        target_actions, _, target_values = [target.to(self.device) for target in targets]
        return self._update_ppo(
            obs=obs,
            deterministic=deterministic,
            target_actions=target_actions,
            target_value=target_values,
            criterion=criterion,
            optimizers=optimizer,
            vf_coef=vf_coef,
        )

    def kl_learning(
        self,
        obs: torch.Tensor,
        targets: tuple,
        criterion: nn.MSELoss,
        optimizer: torch.optim.Optimizer,
        projection_type: str = "M-Projection",
        vf_coef: float = 0.5,
    ):
        """Imitation learning with KL divergence as objective.

        :param targets: mean and std of iLQR, which is a maximum entropy controller
        :param projection_type: I-Projection or M-Projection
        """
        assert projection_type in ["I-Projection", "M-Projection"]

        obs = obs.to(self.device)
        target_actions, target_action_stds, target_values = [target.to(self.device).float() for target in targets]
        model = self.model.policy.to(self.device)

        features = model.extract_features(obs)
        latent_pi, latent_vf = model.mlp_extractor(features)
        actions_mean = model.action_net(latent_pi)
        # action std is shared across observations in this batch
        actions_std = torch.ones_like(actions_mean) * model.log_std.exp()
        value_pred = model.value_net(latent_vf)
        if "I-Projection" == projection_type:
            kl_action_dist = kl_diag_gaussians(
                ref_mean=actions_mean, ref_std=actions_std, mean=target_actions, std=target_action_stds
            )
        else:
            kl_action_dist = kl_diag_gaussians(
                ref_mean=target_actions, ref_std=target_action_stds, mean=actions_mean, std=actions_std
            )
        kl_action_dist += criterion(target_values, value_pred) * vf_coef
        optimizer.zero_grad()
        kl_action_dist.backward()
        optimizer.step()
        return kl_action_dist.item()

    def construct_optimizers(self, learning_rate) -> torch.optim.Optimizer:
        return torch.optim.Adam(self.model.policy.parameters(), lr=learning_rate)

    def _update_ppo(
        self,
        obs,
        deterministic,
        target_actions,
        target_value,
        criterion,
        optimizers,
        vf_coef,
    ):
        out_actions, out_values = self.forward(obs, deterministic)
        actor_loss = criterion(out_actions, target_actions)
        critic_loss = criterion(out_values, target_value)
        actor_loss = actor_loss + vf_coef * critic_loss
        optimizers.zero_grad()
        actor_loss.backward()
        optimizers.step()
        return actor_loss.item()

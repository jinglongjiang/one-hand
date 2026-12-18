import logging
import numpy as np
import torch as th
import torch.nn as nn
from typing import Union, Optional
from tqdm import tqdm
from torch.optim.lr_scheduler import StepLR
from torch.utils.data.dataloader import DataLoader
from stable_baselines3.common.vec_env import VecEnv
from torch.utils.data.dataset import random_split, Dataset

from .utils import EarlyStopping
from ..algorithms.ilqr import NaviLQR
from ..algorithms.kinematicrl import KinematicRL
from ..utils.dataset import ControlDataset, collate_fn
from crowd_sim.models.differential_drive.differential_drive_config import DifferentialDriveConfig


class Imitation:
    """Imitation learning with iLQR"""

    action_bounds = {
        1: {
            "low": DifferentialDriveConfig.CONTROL_LOWER_BOUND[0],
            "high": DifferentialDriveConfig.CONTROL_UPPER_BOUND[0],
        },
        2: {
            "low": DifferentialDriveConfig.CONTROL_LOWER_BOUND[1],
            "high": DifferentialDriveConfig.CONTROL_UPPER_BOUND[1],
        },
    }

    def __init__(self, gamma: float, env: VecEnv, controller: NaviLQR):
        self.env = env
        self.n_envs = env.num_envs
        self.action_shape = env.action_space.shape
        self.obs_shape = env.observation_space.shape
        self.order = controller.order
        self.controller = controller
        self.gamma = gamma
        self.time_step = env.get_attr("time_step")[0]
        self.time_limit = env.get_attr("time_limit")[0]
        self._init_attr()

    def _init_attr(self):
        self.expert_observations = []
        self.expert_actions = []
        self.expert_action_stds = []
        self.expert_values = []

    def _prepare_attr(self, normalize_actions):
        self.expert_action_stds = np.array(self.expert_action_stds)
        clipped_actions = np.clip(
            self.expert_actions,
            self.action_bounds[self.order]["low"],
            self.action_bounds[self.order]["high"],
        )
        if normalize_actions:
            self.expert_action_stds *= 2 / (
                self.action_bounds[self.order]["high"] - self.action_bounds[self.order]["low"]
            )
        self.expert_actions = (
            self.squash_actions(clipped_actions, order=self.order) if normalize_actions else clipped_actions
        )
        self.expert_observations = np.array(self.expert_observations)
        self.expert_values = np.array(self.expert_values).reshape(-1, 1)

    def get_imitation_data(self, n_episodes, save_path, normalize_actions: bool, use_kl: bool = True):
        """
        Use iLQR to solve imitation environment

        :param use_kl: whether to use iLQR stds for KL supervision,
            if not, the returning distribution is a Dirac Delta
        """
        logging.info(
            f"Imitation learning with {str(self.controller)} for {n_episodes} episodes, order of action: {self.order}"
        )
        obs = self.env.reset()
        _episodes = 0
        _success_counts = 0
        max_timesteps = int(np.round(self.time_limit / self.time_step))
        _obs = np.zeros((self.n_envs, max_timesteps, self.obs_shape[0]))
        _actions = np.zeros((self.n_envs, max_timesteps, self.action_shape[0]))
        _action_stds = np.zeros((self.n_envs, max_timesteps, self.action_shape[0]))
        _rewards = np.zeros((self.n_envs, max_timesteps))
        time_idx = np.zeros(self.n_envs, dtype=int)
        env_idx = np.arange(self.n_envs, dtype=int)
        pbar = tqdm(total=n_episodes, desc="Collecting iLQR expert data")
        while _episodes < n_episodes:
            g_xs = np.array(self.env.env_method("get_robot_goal"))
            curr_x = np.array(self.env.env_method("get_robot_state"))
            actions, cov = self.controller.predict(
                curr_x,
                g_xs,
                self.env,
                deterministic=True,
                return_distribution=True,
            )
            if use_kl:
                # if not using kl for supervision, distribution should be Dirac Delta with std = 0
                cov = np.maximum(cov, 1e-2)
                _action_stds[env_idx, time_idx] = np.sqrt(cov)

            _actions[env_idx, time_idx] = actions
            _obs[env_idx, time_idx] = obs
            obs, rewards, dones, infos = self.env.step(actions)
            _rewards[env_idx, time_idx] = rewards
            if any(dones):
                new_successes = self._update_memory(_actions, _action_stds, _obs, _rewards, dones, infos, success_only=True)
                _success_counts += new_successes
                self.controller.reinitialize(dones)
                time_idx[dones] = 0
                completed = np.count_nonzero(dones)
                _episodes += completed
                pbar.update(completed)
                pbar.set_postfix(successes=f"{_success_counts}/{_episodes}")
                logging.info(f"Current progress: {_episodes}/{n_episodes}, new successes: {new_successes}")
            time_idx[~dones] += 1

        pbar.close()

        self._prepare_attr(normalize_actions)
        np.savez_compressed(
            save_path,
            expert_actions=self.expert_actions,
            expert_action_stds=self.expert_action_stds,
            expert_observations=self.expert_observations,
            expert_values=self.expert_values,
        )
        # reinitialize and prepare for DAgger
        self._init_attr()

        logging.info(
            f"Imitation learning finished, data saved to {save_path}. Success rates: {_success_counts * 100 / n_episodes:.2f}%"
        )

    def DAgger(
        self,
        rl: KinematicRL,
        dagger_episodes,
        normalize_actions: bool,
        use_kl: bool,
        batch_size,
        dagger_lr,
        init_dataset: Optional[Dataset] = None,
    ):
        """
        Dagger training and return aggregated dataset

        :param init_dataset: if passed, use as initial dataset for aggregation
        """
        logging.info(f"DAgger training for {dagger_episodes} episodes")
        self._init_attr()  # using self.expert_* to construct dataset
        obs = self.env.reset()
        _episodes = 0
        _success_counts = 0
        max_timesteps = int(np.round(self.time_limit / self.time_step))
        _obs = np.zeros((self.n_envs, max_timesteps, self.obs_shape[0]))
        _actions = np.zeros((self.n_envs, max_timesteps, self.action_shape[0]))
        _action_stds = np.zeros((self.n_envs, max_timesteps, self.action_shape[0]))
        _rewards = np.zeros((self.n_envs, max_timesteps))
        time_idx = np.zeros(self.n_envs, dtype=int)
        env_idx = np.arange(self.n_envs, dtype=int)
        while _episodes < dagger_episodes:
            actions_rl, _ = rl.predict(obs, deterministic=True)
            g_xs = np.array(self.env.env_method("get_robot_goal"))
            curr_x = np.array(self.env.env_method("get_robot_state"))
            actions_control, cov = self.controller.predict(
                curr_x,
                g_xs,
                self.env,
                deterministic=True,
                return_distribution=True,
            )
            if use_kl:
                cov = np.maximum(cov, 1e-2)
                _action_stds[env_idx, time_idx] = np.sqrt(cov)

            _actions[env_idx, time_idx] = actions_control
            _obs[env_idx, time_idx] = obs
            obs, rewards, dones, infos = self.env.step(actions_rl)
            _rewards[env_idx, time_idx] = rewards
            if any(dones):
                _success_counts += self._update_memory(_actions, _action_stds, _obs, _rewards, dones, infos, success_only=False)
                self.controller.reinitialize(dones)
                time_idx[dones] = 0
                _episodes += np.count_nonzero(dones)
            time_idx[~dones] += 1

        logging.info(f"Dagger finished, success rate: {_success_counts * 100 / _episodes:.2f}%")
        # aggregate dataset with new experiences
        self._prepare_attr(normalize_actions)
        agg_dataset = ControlDataset(
            self.expert_observations, self.expert_actions, self.expert_action_stds, self.expert_values
        )
        if init_dataset is not None:
            agg_dataset = init_dataset + agg_dataset  # slicing starts at the end

        self.learn_from_control(
            student=rl,
            dataset=agg_dataset,
            batch_size=batch_size,
            epochs=1,
            scheduler_gamma=None,
            learning_rate=dagger_lr,
            train_percent=0.99,  # no validation for dagger
            use_kl=use_kl,
        )
        self.env.reset()  # reinitialize
        return agg_dataset

    @classmethod
    def learn_from_control(
        cls,
        student: KinematicRL,
        dataset: Union[str, ControlDataset],
        batch_size=128,
        epochs=100,
        scheduler_gamma: Union[float, None] = 0.1,
        learning_rate=0.3,
        seed=42,
        train_percent: float = 0.8,
        use_kl=False,
    ):
        """imitation learning, second order actions output by the network will be converted to first order for MSE
        :param (str | ControlDataset) dataset: path to saved .npz file (for imitation learning), or ControlDataset (for DAgger learning)
        :param (bool) imitation_learning: current training phase
        """
        th.manual_seed(seed)
        use_cuda = th.cuda.is_available()
        device = th.device("cuda" if use_cuda else "cpu")
        kwargs = {"num_workers": 1, "pin_memory": True} if use_cuda else {}
        criterion = nn.MSELoss()
        _lr_threshold = 0.0001

        def _train():
            student.model.policy.set_training_mode(True)
            for obs, data in train_loader:
                if use_kl:
                    student.kl_learning(
                        obs=obs,
                        targets=data,
                        criterion=criterion,
                        optimizer=optimizer,
                        vf_coef=0.5,
                    )
                else:
                    student.imitation_learning(
                        obs=obs,
                        deterministic=False,
                        targets=data,
                        criterion=criterion,
                        optimizer=optimizer,
                        vf_coef=0.5,
                    )

        def _validate():
            student.model.policy.set_training_mode(False)
            test_loss = 0.0
            with th.no_grad():
                for obs, data in test_loader:
                    obs = obs.to(device)
                    target_action, _, target_value = [each.to(device) for each in data]
                    # actions, values, log_std (same elements for diagonal covariance)
                    out_action, out_value = student.forward(obs, deterministic=True)
                    test_loss += criterion(target_value, out_value)
                    test_loss += criterion(target_action, out_action)

            test_loss /= len(test_loader.dataset)
            logging.info("Validation average loss: {:.4f}".format(test_loss))
            return test_loss

        # load training data
        train_dataset, test_dataset = cls.generate_dataset(dataset, train_percent=train_percent)
        train_loader = DataLoader(
            dataset=train_dataset, batch_size=batch_size, shuffle=True, collate_fn=collate_fn, **kwargs
        )
        test_loader = DataLoader(
            dataset=test_dataset, batch_size=batch_size, shuffle=True, collate_fn=collate_fn, **kwargs
        )
        eval_interval = max(int(epochs / 3), 2)
        early_stopping = EarlyStopping(patience=3, min_delta=0.01)

        optimizer = student.construct_optimizers(learning_rate=learning_rate)
        scheduler = None
        if scheduler_gamma is not None:
            scheduler = StepLR(optimizer, step_size=eval_interval, gamma=scheduler_gamma)

        logging.info(f"supervised learning for {epochs} epochs, eval interval: {eval_interval}")
        for epoch in range(1, epochs + 1):
            _train()
            if epoch % eval_interval == 0:
                validation_loss = _validate()
                if early_stopping.early_stop(validation_loss):
                    logging.info(f"Early stopping on epoch {epoch}, current validation loss: {validation_loss}")
                    break
            if scheduler is not None:
                if optimizer.param_groups[0]["lr"] > _lr_threshold:
                    scheduler.step()
                else:
                    optimizer.param_groups[0]["lr"] = _lr_threshold
                    scheduler = None

    @classmethod
    def generate_dataset(cls, dataset: Union[str, ControlDataset], train_percent=0.8):
        """
        :param dataset: path to `*.npz` files, or `torch.Dataset`
        :param train_percent: percentage of training data
        """
        control_dataset = None
        if isinstance(dataset, str):
            data = np.load(dataset)
            control_dataset = ControlDataset(
                data["expert_observations"],
                data["expert_actions"],
                data["expert_action_stds"],
                data["expert_values"],
            )
        else:
            control_dataset = dataset
        train_size = int(train_percent * len(control_dataset))
        test_size = len(control_dataset) - train_size
        return random_split(control_dataset, [train_size, test_size])

    def _update_memory(self, actions, action_stds, obs, rewards, dones, infos, success_only: bool = True):
        success_counts = 0

        for i in np.where(dones)[0]:
            if infos[i]["reachgoal"]:
                success_counts += 1
            predicate = infos[i]["reachgoal"] if success_only else True
            if predicate:
                episode_len = infos[i]["timestep"]
                self.expert_observations.extend(obs[i, :episode_len].tolist())
                self.expert_actions.extend(actions[i, :episode_len].tolist())
                self.expert_action_stds.extend(action_stds[i, :episode_len].tolist())
                # compute state value
                values = [0] * episode_len
                values[-1] = rewards[i][episode_len - 1]
                for t in range(episode_len - 2, -1, -1):
                    values[t] = rewards[i][t] + self.gamma * values[t + 1]
                self.expert_values.extend(values)

        return success_counts

    @classmethod
    def scale_actions(cls, actions, order: int, device="cpu") -> Union[th.Tensor, np.ndarray]:
        """For continuous actor that outputs a squashed distribution between [-1, 1]
        (like using tanh in SAC), scale the action back (only in imitation learning)
        Args:
            actions (th.tensor) : shape (b, 2)
        Returns:
            out (th.tensor): shape (b, 2)
        """
        action_lw = cls.action_bounds[order]["low"]
        action_up = cls.action_bounds[order]["high"]
        if isinstance(actions, th.Tensor):
            action_lw = th.from_numpy(action_lw).to(device).float()
            action_up = th.from_numpy(action_up).to(device).float()
        return (0.5 * (actions + 1.0) * (action_up - action_lw)) + action_lw

    @classmethod
    def squash_actions(cls, actions, order: int, device="cpu") -> Union[th.Tensor, np.ndarray]:
        """Squash actions to [-1, 1]"""
        action_lw = cls.action_bounds[order]["low"]
        action_up = cls.action_bounds[order]["high"]
        if isinstance(actions, th.Tensor):
            action_lw = th.from_numpy(action_lw).to(device).float()
            action_up = th.from_numpy(action_up).to(device).float()
        return ((actions - action_lw) * 2 / (action_up - action_lw)) - 1.0

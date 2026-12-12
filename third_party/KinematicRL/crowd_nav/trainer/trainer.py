import os
import torch
import logging
import numpy as np
from tqdm import tqdm
from copy import deepcopy

from .imitation import Imitation
from ..evaluator import Evaluator
from ..algorithms.ilqr import NaviLQR
from ..algorithms.kinematicrl import KinematicRL
from crowd_sim import make_env, make_vectorized_env
from crowd_sim.wrappers.evalwrapper import EvalEnvWrapper
from ..utils.dataset import ControlDataset, generate_subdataset
from crowd_sim.models.differential_drive.differential_drive_config import DifferentialDriveConfig
from crowd_sim.wrappers import (
    pastObsWrapper_fn,
    validHumanMaskWrapper_fn,
    normalizeActionsWrapper_fn,
    domainRandWrapper_fn,
)
from crowd_nav.algorithms.ilqr.costs.differential_drive_nav_cost import DifferentialDriveNavCostConfig


class Trainer:
    def __init__(
        self,
        env_config: dict,
        policy_config: dict,
        train_config: dict,
        monitor_dir: str,
        robot_ilqr_config: dict,
    ):
        self.env_config = env_config
        self.order = env_config["Robot"]["order"]
        self.train_config = train_config
        self.n_envs = train_config["n_envs"]
        self.gamma = train_config["gamma"]
        self.normalize_actions = train_config["rl"]["normalize_actions"]
        self.rl_episodes = train_config["rl"]["rl_episodes"]
        self.rl_learning_rate = train_config["rl"]["rl_learning_rate"]
        self.rl_batch_size = train_config["rl"]["rl_batch_size"]
        self.max_human_num = env_config["Sim"]["max_human_num"]
        self.human_range = env_config["Sim"]["human_range"]
        self.randomize_human_num = len(self.human_range) != 1
        self.handle_pad_obs = self.randomize_human_num or self.max_human_num > max(self.human_range)
        self.init_human_num = np.min(self.human_range)
        # wrapper classes
        pastObsWrapper = pastObsWrapper_fn(n_past=policy_config["KinematicRLPolicy"]["n_past"])
        humanMaskWrapper = validHumanMaskWrapper_fn()
        train_wrappers, imitation_wrappers = [], []
        if self.normalize_actions:
            train_wrappers.append(normalizeActionsWrapper_fn())
        if self.randomize_human_num:
            train_wrappers.append(domainRandWrapper_fn())
            imitation_wrappers.append(domainRandWrapper_fn())
        if self.handle_pad_obs:
            train_wrappers.append(humanMaskWrapper)
            imitation_wrappers.append(humanMaskWrapper)
        train_wrappers.extend([pastObsWrapper])
        imitation_wrappers.extend([pastObsWrapper])
        self.train_env = make_vectorized_env(
            config=env_config,
            n_envs=self.n_envs,
            wrappers=train_wrappers,
            n_episodes=self.rl_episodes,
            monitor_dir=monitor_dir,
        )
        self.train_env.reset()

        self.il_episodes = train_config["il"]["il_episodes"]
        self.il_epochs = train_config["il"]["il_epochs"]
        self.bc_learning_rate = train_config["il"]["bc_learning_rate"]
        self.dagger_learning_rate = train_config["il"]["dagger_learning_rate"]
        self.il_batch_size = train_config["il"]["il_batch_size"]
        self.use_kl = train_config["il"]["use_kl"]
        self.imitation_env = make_vectorized_env(
            config=env_config,
            n_envs=self.n_envs,
            n_episodes=self.il_episodes,
            wrappers=imitation_wrappers,
        )

        eval_env = make_env(config=env_config, wrappers=imitation_wrappers)()
        self.eval_env = EvalEnvWrapper(eval_env)
        self.val_num = self.eval_env.unwrapped.case_size["val"]
        self.test_num = self.eval_env.unwrapped.case_size["test"]
        self.device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

        """ iLQR setup """
        ilqr_config = policy_config["iLQR"]
        model_config = DifferentialDriveConfig(order=self.order)
        cost_config = DifferentialDriveNavCostConfig(
            model_config=model_config,
            safety_buffer=1.5 + env_config["Human"]["common"]["radius"] + env_config["Robot"]["common"]["radius"],
            ilqr_weights=robot_ilqr_config["ilqr"],
        )

        self.controller = NaviLQR(
            n_envs=self.n_envs, model_config=model_config, cost_config=cost_config, ilqr_config=ilqr_config
        )
        # add additional information
        kinematicrl_config = deepcopy(policy_config["KinematicRLPolicy"])
        kinematicrl_config["handle_pad_obs"] = self.handle_pad_obs
        kinematicrl_config["robot_state_dims"] = self.eval_env.unwrapped.robot_state_dims
        kinematicrl_config["human_state_dims"] = self.eval_env.unwrapped.human_state_dims
        kinematicrl_config["max_human_num"] = self.max_human_num
        self.rl = KinematicRL()
        self.rl.setup_training(
            env=self.train_env,
            policy_config=kinematicrl_config,
            n_episodes=self.rl_episodes,
            learning_rate=self.rl_learning_rate,
            batch_size=self.rl_batch_size,
            verbose=1,
            device=self.device,
        )

    def imitation_learning(
        self,
        data_gather_episodes: int,
        train_episodes: int,
        save_data_path: str,
        imitation_model_path: str,
    ):
        """
        :return best_mean_reward: best mean reward received in imitation learning
        """
        bc_episodes = int(train_episodes * 0.5)
        dagger_episodes = train_episodes - bc_episodes
        logging.info(f"dagger for {dagger_episodes} episodes, bc for {bc_episodes} episodes")
        supervised = Imitation(gamma=self.gamma, env=self.imitation_env, controller=self.controller)
        if not os.path.exists(save_data_path):
            supervised.get_imitation_data(
                n_episodes=data_gather_episodes,
                save_path=save_data_path,
                normalize_actions=self.normalize_actions,
                use_kl=self.use_kl,
            )
        data_control = np.load(save_data_path)
        _data_control = ControlDataset(
            data_control["expert_observations"],
            data_control["expert_actions"],
            data_control["expert_action_stds"],
            data_control["expert_values"],
        )
        best_mean_reward = float("-inf")
        iter_times = 5
        bc_each = int(bc_episodes / iter_times)
        for _ in range(iter_times):
            supervised.learn_from_control(
                student=self.rl,
                dataset=_data_control,
                learning_rate=self.bc_learning_rate,
                batch_size=self.il_batch_size,
                epochs=bc_each,
                use_kl=self.use_kl,
            )
            mean_reward, _ = self._evaluate(phase="val")
            if mean_reward > best_mean_reward:
                best_mean_reward = mean_reward
                logging.info(f"New best reward in behavior cloning, saving model")
                self.rl.save(imitation_model_path)
        # DAgger training
        iter_times = 4
        dagger_each = int(dagger_episodes / iter_times)
        init_dataset = generate_subdataset(dataset=_data_control, subset_size=int(1e4), shuffle=True)
        for _ in range(iter_times):
            agg_dataset = supervised.DAgger(
                rl=self.rl,
                dagger_episodes=dagger_each,
                normalize_actions=self.normalize_actions,
                use_kl=self.use_kl,
                batch_size=self.il_batch_size,
                dagger_lr=self.dagger_learning_rate,
                init_dataset=init_dataset,
            )
            init_dataset = generate_subdataset(
                dataset=init_dataset + agg_dataset,
                subset_size=int(1e4),
                shuffle=False,
            )
            mean_reward, _ = self._evaluate(phase="val")
            if mean_reward > best_mean_reward:
                best_mean_reward = mean_reward
                logging.info(f"New best reward in DAgger, saving model")
                self.rl.save(imitation_model_path)
        tqdm.write(f"Finish Imitation learning with best reward: {best_mean_reward:.2f}, saving weights")

    def train(self, save_data_path, save_model_dir):
        trained_model_path = os.path.join(save_model_dir, "trained_PPO")
        imitation_model_path = os.path.join(save_model_dir, "imitation_PPO")
        self.imitation_learning(
            data_gather_episodes=self.il_episodes,
            train_episodes=self.il_epochs,
            save_data_path=save_data_path,
            imitation_model_path=imitation_model_path,
        )
        self.rl.load(imitation_model_path)
        self.rl.learn(best_model_save_dir=save_model_dir, eval_env=self.eval_env)
        self._evaluate(phase="test")
        self.rl.save(trained_model_path)

    def _evaluate(self, phase: str):
        return Evaluator.evaluate_policy(
            phase=phase,
            n_eval_episodes=self.test_num if "test" == phase else self.val_num,
            eval_env=self.eval_env,
            model=self.rl,
        )

import os
import logging
import numpy as np
from tqdm import tqdm
from stable_baselines3.common.callbacks import BaseCallback

from crowd_nav.evaluator import Evaluator
from crowd_sim.wrappers.evalwrapper import EvalEnvWrapper


class EvalCallback(BaseCallback):
    """Evaluate agent on eval environment after training for certain timesteps"""

    def __init__(
        self,
        eval_env,
        eval_freq: int,
        best_model_save_dir: str,
        verbose: int = 0,
    ):
        super().__init__(verbose)
        if not isinstance(eval_env, EvalEnvWrapper):
            self.eval_env = EvalEnvWrapper(eval_env)
        else:
            self.eval_env = eval_env
        self.val_num = eval_env.unwrapped.case_size["val"]
        self.eval_freq = eval_freq
        self.best_mean_reward = -np.inf
        self.best_model_save_dir = best_model_save_dir

    def _init_callback(self) -> None:
        os.makedirs(self.best_model_save_dir, exist_ok=True)

    def _on_step(self) -> bool:
        if self.num_timesteps % self.eval_freq == 0:
            msg = f"Evaluating agent after training for {self.num_timesteps} timesteps"
            logging.info(msg)
            tqdm.write(msg)
            mean_reward, _ = Evaluator.evaluate_policy(
                phase="val",
                n_eval_episodes=self.val_num,
                eval_env=self.eval_env,
                model=self.model,
            )
            if mean_reward > self.best_mean_reward:
                self.best_mean_reward = mean_reward
                msg = (
                    f"Found new best reward {self.best_mean_reward:.2f} at time step {self.num_timesteps}, saving model"
                )
                tqdm.write(msg)
                logging.info(msg)
                self.model.save(os.path.join(self.best_model_save_dir, "best_model"))
        return True

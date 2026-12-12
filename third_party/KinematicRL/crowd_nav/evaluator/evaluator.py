import os
import json
import logging
import numpy as np
import pandas as pd
from tqdm import tqdm
import gymnasium as gym

from crowd_sim.common.types import FullState
from crowd_sim.wrappers.evalwrapper import EvalEnvWrapper
from crowd_sim.models.differential_drive.differential_drive_config import DifferentialDriveConfig


class Evaluator:
    """
    Evaluate the kinematic and navigation performance of the agent on the test set of the simulation environment.
    ---------
    Criteria:
    1. delta omega
    2. delta a
    3. mean speed
    4. mean curvature
    1. success rate
    2. collision rate
    3. navigation time
    4. frequency of being too close to human
    """

    def __init__(self, eval_env: gym.Env, model, out_dir: str, prefix: str = "eval"):
        """
        :param eval_env: the evaluation environment, need to be of the same type
            with the training environment. Note: cant be a VecEnv, since we will be needing
            the robot within the environment.
        :param model: the saved model after training
        :param out_dir: name of the output directory
        """
        self.env = EvalEnvWrapper(eval_env)
        self.model = model
        self.order = self.env.unwrapped.robot_order
        self.eval_episodes = self.env.unwrapped.case_size["test"]
        self.time_step = self.env.unwrapped.time_step  # for acceleration calculation
        self.dir = out_dir
        self.path = os.path.join(self.dir, f"{prefix}.json")
        self.data = None
        os.makedirs(self.dir, exist_ok=True)
        # evaluation criteria
        self.omega = []
        self.a = []
        self.speed = []
        self.curvature = []
        self.success_rate = 0.0
        self.collision_rate = 0.0
        self.metrics = ["v", "w", "a", "curvature"]
        self.v_max, self.w_max = DifferentialDriveConfig.CONTROL_UPPER_BOUND[0]
        self.a_max, self.alpha_max = DifferentialDriveConfig.CONTROL_UPPER_BOUND[1]
        # for trajectory rendering
        human_columns = [
            [f"h{human_idx}_px", f"h{human_idx}_py", f"h{human_idx}_vx", f"h{human_idx}_vy", f"h{human_idx}_theta"]
            for human_idx in range(self.env.unwrapped.human_num)
        ]
        self.columns = ["px", "py", "vx", "vy", "theta"] + np.concatenate(human_columns).tolist() + ["time_step"]

    def states_to_df(self, states):
        ret_state = None
        for idx, each_state in enumerate(states):
            curr_state = []
            self_state: FullState = each_state[0]
            human_states: list[FullState] = each_state[1]
            curr_state = np.concatenate([curr_state, self_state.position, self_state.velocity, (self_state.theta,)])
            for each in human_states:
                curr_state = np.concatenate([curr_state, each.position, each.velocity, (each.theta,)])
            curr_state = np.concatenate([curr_state, (idx * self.time_step,)])
            if ret_state is not None:
                ret_state = np.vstack([ret_state, curr_state])
            else:
                ret_state = curr_state
        return pd.DataFrame(ret_state, columns=self.columns)

    @classmethod
    def evaluate_policy(cls, phase: str, n_eval_episodes, eval_env: EvalEnvWrapper, model):
        sr, cr = 0.0, 0.0
        time = []
        _reward = []
        for _ in range(n_eval_episodes):
            obs, info = eval_env.reset(phase=phase)
            done = False
            reward_ = 0.0
            while not done:
                actions, _ = model.predict(obs, deterministic=True)
                obs, reward, terminated, truncated, info = eval_env.step(actions)
                done = terminated or truncated
                reward_ += reward
            sr += info["reachgoal"]
            cr += info["collision"]
            time.append(info["timestep"])
            _reward.append(reward_)
        mean_reward, std_reward = np.mean(_reward), np.std(_reward)
        sr /= n_eval_episodes
        cr /= n_eval_episodes
        nav_time = np.mean(time) * eval_env.unwrapped.time_step
        eval_msg = (
            "IN {}, reward {:.2f}+/-{:.2f}, success rate {:.2f}, collision rate {:.2f}, average nav time {:.2f}".format(
                phase.upper(), mean_reward, std_reward, sr, cr, nav_time
            )
        )
        logging.info(eval_msg)
        tqdm.write(eval_msg)
        return mean_reward, std_reward

    def evaluate(self, rule="mixed", render=False, **kwargs):
        """Evaluate given policy, render and save as specified
        :param kwargs: contains save (bool), and save_path (str, if save = true)
        :return:
            omega: all angular velocities in eval_episodes, shape (eval_episodes, len(episode))
            speed: mean linear velocity in eval_episodes, shape (eval_episodes, )
            a: delta acceleration in eval_episodes, shape (eval_episodes, len(episode) - 2)
            curvature: curvature for each episode, shape (eval_episodes, len(episode) - 2)
            success_rate  : number of goal reaching cases / eval episodes, scalar
            collision_rate: number of collisions / eval episodes, scalar
            nav_time      : average time steps took to reach the goal, scalar
            danger_freq   : frequency of invading humans' social distance, scalar
        """
        success_count, collision_count = 0, 0
        time, danger, dmin = [], [], []
        rewards = []
        for i in tqdm(range(self.eval_episodes)):
            obs, info = self.env.reset(phase="test", rule=rule)
            done = False
            omega, speed, position = [], [], []
            episodic_reward = 0.0
            while not done:
                action, _ = self.model.predict(obs, deterministic=True)
                if 1 == self.order:
                    speed.append(action[0])
                    omega.append(action[1])
                else:
                    converted_actions = self.env.unwrapped.robot.convert_to_first_order(action, self.time_step)
                    speed.append(converted_actions[0])
                    omega.append(converted_actions[1])
                position.append((self.env.unwrapped.robot.get_position()))

                obs, reward, terminated, truncated, info = self.env.step(action)
                done = terminated or truncated
                episodic_reward += reward

            if render:
                self.env.render()
            if kwargs.pop("save", False):
                save_path = os.path.join(kwargs.pop("save_path"), f"eval_case{i}.csv")
                states = self.states_to_df(self.env.unwrapped.get_states())
                states.to_csv(save_path, index=False)

            rewards.append(episodic_reward)
            success_count += info["reachgoal"]
            collision_count += info["collision"]
            time.append(info["timestep"])
            danger.append(info["danger"] / info["timestep"])
            if info["danger"] != 0:
                dmin.append(info["dmin"])
            self.omega.append(omega)
            self.speed.append(speed)
            speed = np.array(speed)
            a = (speed[1:] - speed[:-1]) / self.time_step
            jerk = (a[1:] - a[:-1]) / self.time_step
            self.a.append(jerk.tolist())  # jerk
            self.curvature.append(self._curvature(position))
        time = np.array(time) * self.time_step
        self.success_rate = success_count / self.eval_episodes
        self.collision_rate = collision_count / self.eval_episodes
        self.data = {
            "w_of": self._oscillation_frequency("w"),
            "v_of": self._oscillation_frequency("v"),
            "delta_a": self._mean_std("a"),
            "curvature": self._mean_std("curvature"),
            "success_rate": self.success_rate,
            "collision_rate": self.collision_rate,
            "nav_time": [np.mean(time), np.std(time)],
            "danger_freq": [np.mean(danger), np.std(danger)],
            "min_dist": [np.mean(dmin), np.std(dmin)],
            "reward": [np.mean(rewards), np.std(rewards)],
        }
        self._write()

    def _curvature(self, position):
        curvature = []
        for i in range(len(position) - 2):
            curvature.append(self._circum_radius(position[i], position[i + 1], position[i + 2]))
        return curvature

    def _circum_radius(self, p1: tuple, p2: tuple, p3: tuple):
        p1 = np.array(p1)
        p2 = np.array(p2)
        a = np.linalg.norm((p1 - p2))
        b = np.linalg.norm((p1 - p3))
        c = np.linalg.norm((p2 - p3))
        p = (a + b + c) / 2.0
        S = np.sqrt(max(p * (p - a) * (p - b) * (p - c), 0.0))
        return 4 * S / (a * b * c + 1e-6)  # if collinear, follow convention of returning 0.

    def _write(self):
        assert self.data is not None, "No evaluation result!"
        with open(self.path, "w") as out_file:
            json.dump(self.data, out_file)

    def load(self, path):
        """
        :param path: path leading to eval.json
        :return data: the dictionary containing evaluation results
        """
        with open(path, "r") as in_file:
            data = json.load(in_file)
        return data

    def _oscillation_frequency(self, criterion: str):
        """Compute the frequency of drastic changes of
        1. speed
        2. omega
        """
        assert criterion in ["v", "w"]
        count = []
        data_ = self.speed if "v" == criterion else self.omega
        epsilon = 1e-3
        threshold_ = self.a_max * self.time_step if "v" == criterion else self.alpha_max * self.time_step
        threshold_ += epsilon
        for each in data_:
            speed = np.array(each)
            speed = speed[1:] - speed[:-1]  # obtain delta v / omega
            freq = np.count_nonzero(np.abs(speed) > threshold_) / len(speed)
            count.append(freq)
        return np.mean(count)

    def _mean_std(self, criterion: str):
        """Compute the mean and standard deviation of jerk and curvature

        :return (mean, std) tuple
        """
        assert criterion in ["a", "curvature"]
        data_ = [np.abs(acc) for acc in self.a] if "a" == criterion else self.curvature
        # clean data to avoid those having only one element
        data_ = [each for each in data_ if len(each) > 1]
        means = [np.mean(episode) for episode in data_]
        stds = [np.std(episode) for episode in data_]
        lengths = [len(episode) for episode in data_]
        total_length = sum(lengths)
        mean_total = sum(m * l for m, l in zip(means, lengths)) / total_length
        variance_total = sum(l * (s**2 + (m - mean_total) ** 2) for m, s, l in zip(means, stds, lengths)) / total_length
        std_total = np.sqrt(variance_total)
        return mean_total, std_total

"""Collect matched one-step teacher/student outcomes during training."""

import numpy as np
from stable_baselines3.common.vec_env import DummyVecEnv, VecEnvWrapper

from .env import CircleTrainingReset
from .pair import matched_successor


class PairedTrainingEnv(VecEnvWrapper):
    """Wrap the native training vector env; stores one pair per environment-step.

    This caches complete observations for a rollout, so memory and teacher
    compute grow with rollout length and number of environments.
    """

    def __init__(self, venv, controller):
        if not isinstance(venv, DummyVecEnv) or any(not isinstance(e, CircleTrainingReset) for e in venv.envs):
            raise ValueError("Expected the DummyVecEnv from make_train_env")
        super().__init__(venv)
        self.controller = controller
        self._pairs = []
        self._obs = None
        self._pending = None
        self.teacher_calls = 0
        self.branch_steps = 0
        self.live_steps = 0

    def reset(self):
        self.controller.reinitialize()
        self._pairs.clear()
        self._pending = None
        self._obs = self.venv.reset().copy()
        return self._obs.copy()

    def step_async(self, actions):
        if self._obs is None or self._pending is not None:
            raise RuntimeError("Reset first and finish any pending step")
        actions = np.asarray(actions)
        if actions.shape != (self.num_envs, 2) or not np.isfinite(actions).all():
            raise ValueError("Expected one finite two-dimensional action per environment")
        states = np.asarray(self.venv.env_method("get_robot_state"))
        goals = np.asarray(self.venv.env_method("get_robot_goal"))
        self.teacher_calls += 1
        teacher, _ = self.controller.predict(states, goals, self.venv, deterministic=True, return_distribution=True)
        teacher = np.asarray(teacher)
        if teacher.shape != actions.shape or not np.isfinite(teacher).all():
            raise ValueError("Teacher returned invalid actions")
        low, high = [], []
        for env in self.venv.envs:
            raw = env.unwrapped
            velocity = np.asarray(raw.robot.get_velocity())
            max_velocity = np.asarray(raw.robot.constraint[:2])
            max_acceleration = np.asarray(raw.robot.constraint[2:])
            low.append(np.maximum(-max_acceleration, (-max_velocity - velocity) / raw.time_step))
            high.append(np.minimum(max_acceleration, (max_velocity - velocity) / raw.time_step))
        low, high = np.asarray(low), np.asarray(high)
        student_action = np.clip(actions, low, high)
        teacher_action = np.clip(teacher, low, high)
        branches = []
        for env, action in zip(self.venv.envs, teacher_action):
            branches.append(matched_successor(env, action))
            self.branch_steps += 1
        self._pending = (self._obs.copy(), teacher_action, student_action, low, high, branches)
        self.venv.step_async(actions)

    def step_wait(self):
        if self._pending is None:
            raise RuntimeError("No step is pending")
        obs, rewards, dones, infos = self.venv.step_wait()
        self.live_steps += self.num_envs
        previous, teacher, student, low, high, branches = self._pending
        for i, (teacher_obs, teacher_reward, teacher_terminated, _teacher_truncated) in enumerate(branches):
            student_obs = infos[i]["terminal_observation"] if dones[i] else obs[i]
            student_terminated = bool(dones[i] and not infos[i].get("TimeLimit.truncated", False))
            self._pairs.append(dict(obs=previous[i].copy(), teacher_action=teacher[i].copy(),
                                    student_action=student[i].copy(), low=low[i].copy(), high=high[i].copy(),
                                    teacher_next=teacher_obs.copy(), student_next=student_obs.copy(),
                                    teacher_reward=teacher_reward, student_reward=rewards[i],
                                    teacher_terminal=bool(teacher_terminated), student_terminal=student_terminated))
        if np.any(dones):
            self.controller.reinitialize(dones)
        self._obs = obs.copy()
        self._pending = None
        return obs, rewards, dones, infos

    def pop_pairs(self):
        if not self._pairs:
            return {}
        pairs, self._pairs = self._pairs, []
        return {key: np.asarray([row[key] for row in pairs]) for key in pairs[0]}

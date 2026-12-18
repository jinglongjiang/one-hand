import numpy as np
import gymnasium as gym
from collections import deque


class ValidHumanMaskWrapper(gym.ObservationWrapper):
    """When environment returns varying number of humans, modify obs to contain a mask
    indicating valid number of humans.
    """

    def __init__(self, env):
        super().__init__(env)
        self.mask_len = self.env.unwrapped.max_human_num
        obs_shape = self.env.observation_space.shape
        self.observation_space = gym.spaces.Box(
            low=-np.inf, high=np.inf, shape=(obs_shape[0] + self.mask_len,), dtype=self.env.observation_space.dtype
        )

    def observation(self, observation: np.ndarray) -> np.ndarray:
        human_mask = np.zeros(self.mask_len)
        human_mask[: self.env.unwrapped.human_num] = 1  # 1 on valid human position
        return np.concatenate([observation, human_mask])

    def reset(self, seed=None, options={"phase": "train", "test_case": None, "rule": "mixed"}):
        obs, info = self.env.reset(seed=seed, options=options)
        return self.observation(obs), info


class PastObsStackingWrapper(gym.ObservationWrapper):
    def __init__(self, env, n_past):
        super().__init__(env)
        self.n_past = n_past
        self.obs_buffer = deque(maxlen=n_past)
        obs_shape = self.env.observation_space.shape
        self.observation_space = gym.spaces.Box(
            low=-np.inf, high=np.inf, shape=(obs_shape[0] * n_past,), dtype=self.env.observation_space.dtype
        )

    def observation(self, observation: np.ndarray) -> np.ndarray:
        self.obs_buffer.append(observation)
        return np.concatenate(self.obs_buffer)

    def reset(self, seed=None, options={"phase": "train", "test_case": None, "rule": "mixed"}):
        obs, info = self.env.reset(seed=seed, options=options)
        for _ in range(self.n_past - 1):
            self.obs_buffer.append(obs.copy())
        return self.observation(obs), info

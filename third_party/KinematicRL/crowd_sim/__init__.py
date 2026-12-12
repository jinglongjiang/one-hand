import os
import numpy as np
import gymnasium as gym
from typing import Union, Callable
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, SubprocVecEnv

from .crowd_sim import CrowdSim


def make_env(
    config,
    render_mode="train",
    render_file=None,
    seed=None,
    rank=None,
    monitor_dir=None,
    wrappers: list[Callable[[gym.Env], gym.Wrapper]] = [],
) -> Callable[[], gym.Env]:
    """
    Initialize environment with wrappers and monitor wrapper

    :param wrapper: list of wrappers that only accepts gym.Env as argument
    """

    def _init():
        env = CrowdSim(config=config, render_mode=render_mode, render_file=render_file)
        if seed is not None:
            env.reset(seed=seed)
        monitor_path = os.path.join(monitor_dir, str(rank)) if monitor_dir is not None else None
        for wrapper in wrappers:
            env = wrapper(env)
        if monitor_path is not None:
            env = Monitor(env, filename=monitor_path, allow_early_resets=True)
        return env

    return _init


def make_vectorized_env(
    config,
    n_envs: int,
    n_episodes: int,
    wrappers: list[Callable[[gym.Env], gym.Wrapper]] = [],
    vec_env_cls: Union[DummyVecEnv, SubprocVecEnv] = DummyVecEnv,
    monitor_dir: Union[str, None] = None,
):
    """
    Generate vectorized learning environment (seed for each env differently)

    :param int n_episodes: since env is trained (n_episodes / n_envs) each on average,
        the seeding interval is 3 * (n_episodes / n_envs) to avoid redundancy
    :param monitor_dir: path to store `monitor.csv` files, default to None
    :param wrappers: function templates from `wrapper_factory`, should only accept `env` as parameter
    """
    step = max(3 * int(n_episodes / n_envs), 1)
    seeds = np.arange(start=0, stop=n_envs * step, step=step, dtype=int)
    if monitor_dir is not None:
        os.makedirs(monitor_dir, exist_ok=True)
    if isinstance(vec_env_cls, SubprocVecEnv):
        return SubprocVecEnv(
            [
                make_env(
                    config=config,
                    wrappers=wrappers,
                    seed=int(seed),
                    rank=idx,
                    monitor_dir=monitor_dir,
                )
                for idx, seed in enumerate(seeds)
            ],
            start_method="spawn",
        )
    else:
        return DummyVecEnv(
            [
                make_env(
                    config=config,
                    wrappers=wrappers,
                    seed=int(seed),
                    rank=idx,
                    monitor_dir=monitor_dir,
                )
                for idx, seed in enumerate(seeds)
            ]
        )

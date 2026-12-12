"""A non-mutating one-step alternative for native KinematicRL training."""

from copy import copy

import numpy as np

from crowd_sim.crowd_sim import CrowdSim
from crowd_sim.policy.orca import ORCA
from crowd_sim.wrappers.obswrapper import PastObsStackingWrapper
from .env import CircleTrainingReset


def matched_successor(env, action):
    """Return (stacked next observation, reward, terminated, truncated).

    Pass one environment from make_train_env(...).envs, before its live step.
    The returned observation is the terminal observation when a step ends an
    episode, before DummyVecEnv's automatic reset.
    """
    if not isinstance(env, CircleTrainingReset) or not isinstance(env.env, PastObsStackingWrapper):
        raise ValueError("Expected an environment from make_train_env")
    stack = env.env
    raw = stack.env
    action = np.asarray(action)
    if (not isinstance(raw, CrowdSim) or raw.robot.visible or raw.robot.order != 2
            or raw.robot.kinematics != "nonholonomic" or raw.humans is None
            or len(raw.humans) != 5 or any(type(h.policy) is not ORCA for h in raw.humans)
            or stack.n_past != 4 or len(stack.obs_buffer) != 4):
        raise ValueError("Expected an initialized five-person native ORCA training state")
    if action.shape != (2,) or not np.isfinite(action).all():
        raise ValueError("Expected a finite two-dimensional action")

    branch = copy(raw)
    branch.robot = copy(raw.robot)
    branch.humans = [copy(h) for h in raw.humans]
    for human in branch.humans:
        human.policy = copy(human.policy)
        # ORCA rebuilds its solver from the current observable agent states.
        human.policy.sim = None
    branch.info = raw.info.copy()
    branch.states = list(raw.states)
    branch.sensor_mask = list(raw.sensor_mask)
    observation, reward, terminated, truncated, _ = branch.step(action)
    next_stack = np.concatenate([*list(stack.obs_buffer)[1:], observation])
    return next_stack, reward, terminated, truncated

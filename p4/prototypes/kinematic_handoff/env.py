"""KinematicRL's five-person circle training environment."""

from copy import deepcopy

import gymnasium as gym
from stable_baselines3.common.vec_env import DummyVecEnv

from crowd_sim.crowd_sim import CrowdSim
from crowd_sim.wrappers.obswrapper import PastObsStackingWrapper


class CircleTrainingReset(gym.Wrapper):
    def reset(self, *, seed=None, options=None):
        options = dict(options or {})
        if options.get("phase", "train") != "train" or options.get("rule", "circle_crossing") != "circle_crossing":
            raise ValueError("This factory supports circle training only")
        options["phase"] = "train"
        options["rule"] = "circle_crossing"
        return self.env.reset(seed=seed, options=options)


def make_train_env(config, *, seed, n_envs=1, case_stride=100000):
    """Build native four-frame environments; train cases start at seed + rank * case_stride.

    Each reset advances the upstream training case counter. Upstream adds 2000
    to the counter to form the NumPy scene seed; streams can overlap after
    case_stride resets, so callers must budget cases accordingly.
    """
    sim, human, robot = config["Sim"], config["Human"], config["Robot"]
    if not (sim["human_range"] == [5] and sim["max_human_num"] == 5 and sim["circle_radius"] == 4
            and human["policy"]["name"] == "orca" and robot["order"] == 2
            and robot["common"]["kinematics"] == "nonholonomic" and robot["common"]["visible"] is False
            and robot["sensor"]["scan_range"] == 20 and robot["sensor"]["fov"] == 360):
        raise ValueError("Expected native five-person r4, invisible second-order robot and ORCA configuration")
    if (type(seed) is not int or seed < 0 or type(n_envs) is not int or n_envs < 1
            or type(case_stride) is not int or case_stride < 1
            or seed + (n_envs - 1) * case_stride >= 2**32 - 2000):
        raise ValueError("Invalid training seed, environment count, or case stride")

    def make_one(rank):
        def build():
            env = CrowdSim(config=deepcopy(config), render_mode="train")
            env.case_counter["train"] = seed + rank * case_stride
            return CircleTrainingReset(PastObsStackingWrapper(env, n_past=4))
        return build

    return DummyVecEnv([make_one(rank) for rank in range(n_envs)])

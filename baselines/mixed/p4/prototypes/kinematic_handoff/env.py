"""KinematicRL's five-person circle training environment."""

from copy import deepcopy

import gymnasium as gym
import numpy as np
from numpy.linalg import norm
from stable_baselines3.common.vec_env import DummyVecEnv

from crowd_sim.agent import Human
from crowd_sim.crowd_sim import CrowdSim
from crowd_sim.wrappers.obswrapper import PastObsStackingWrapper, ValidHumanMaskWrapper
from crowd_sim.wrappers.domainrandwrapper import DomainRandWrapper


class CircleTrainingReset(gym.Wrapper):
    def reset(self, *, seed=None, options=None):
        options = dict(options or {})
        if options.get("phase", "train") != "train" or options.get("rule", "circle_crossing") != "circle_crossing":
            raise ValueError("This factory supports circle training only")
        options["phase"] = "train"
        options["rule"] = "circle_crossing"
        return self.env.reset(seed=seed, options=options)


# The iLQR expert reached P after a median 1.63x the from-rest kinematic time (G smoke, 50 converge episodes of the
# s101 IL stream, p0/G/expert_converge_stats.json); T is calibrated by this constant.
ARRIVAL_SCALE = 1.6


class ConvergeStartCrowdSim(CrowdSim):
    """Direction G training start: even train cases are the native circle crossing (same draws, same scene);
    odd cases are a converging start. P = (0, y), y ~ U(-2, 2), lies on the robot's fixed (0,-4)->(0,4) path;
    T estimates the robot's arrival at P from rest (a_max, then v_max) times ARRIVAL_SCALE, scaled by U(0.8, 1.2); each person
    starts on the circle of radius v_pref*T (clipped to [2, 6] m) around P at a random angle, with the native
    minimum separation test, and walks to the diametrically opposite point through P. Humans stay native ORCA.
    """

    def _generate_random_humans(self, human_num, rule):
        self.converge_point = None
        if rule != "circle_crossing" or (self.case_counter["train"] - 1) % 2 == 0:  # counter already advanced
            return super()._generate_random_humans(human_num, rule)
        py = np.random.uniform(-2., 2.)
        d = py - self.robot.py
        v, a = self.robot.v_max, self.robot.a_max
        arrival = np.sqrt(2 * d / a) if d <= v * v / (2 * a) else v / a + (d - v * v / (2 * a)) / v
        arrival *= ARRIVAL_SCALE * np.random.uniform(0.8, 1.2)
        self.converge_point = (0., py, arrival)
        self.humans = []
        for _ in range(human_num):
            human = Human(self.config["Human"])
            if self.randomize_attributes:
                human.sample_random_attributes()
            radius = np.clip(human.v_pref * arrival, 2., 6.)
            while True:
                angle = np.random.random() * np.pi * 2
                px, py_h = radius * np.cos(angle), py + radius * np.sin(angle)
                min_dist = human.radius + self.discomfort_dist
                if all(norm((px - o.px, py_h - o.py)) >= min_dist + o.radius
                       and norm((px - o.gx, py_h - o.gy)) >= min_dist + o.radius for o in [self.robot] + self.humans):
                    break
            human.set(px, py_h, -px, 2 * py - py_h, 0, 0, 0)
            self.humans.append(human)


def make_train_env(config, *, seed, n_envs=1, case_stride=100000, start="circle"):
    """Build native four-frame environments; train cases start at seed + rank * case_stride.

    Each reset advances the upstream training case counter. Upstream adds 2000
    to the counter to form the NumPy scene seed; streams can overlap after
    case_stride resets, so callers must budget cases accordingly.
    """
    sim, human, robot = config["Sim"], config["Human"], config["Robot"]
    if not (sim["human_range"] == [4, 5, 6] and sim["max_human_num"] == 6 and sim["circle_radius"] == 4
            and human["policy"]["name"] == "orca" and robot["order"] == 2
            and robot["common"]["kinematics"] == "nonholonomic" and robot["common"]["visible"] is False
            and robot["sensor"]["scan_range"] == 20 and robot["sensor"]["fov"] == 360):
        raise ValueError("Expected native five-person r4, invisible second-order robot and ORCA configuration")
    if start not in ("circle", "converge"):
        raise ValueError("start must be circle or converge")
    if (type(seed) is not int or seed < 0 or type(n_envs) is not int or n_envs < 1
            or type(case_stride) is not int or case_stride < 1
            or seed + (n_envs - 1) * case_stride >= 2**32 - 2000):
        raise ValueError("Invalid training seed, environment count, or case stride")

    def make_one(rank):
        def build():
            env = (CrowdSim if start == "circle" else ConvergeStartCrowdSim)(config=deepcopy(config), render_mode="train")
            env.case_counter["train"] = seed + rank * case_stride
            return CircleTrainingReset(PastObsStackingWrapper(ValidHumanMaskWrapper(DomainRandWrapper(env)), n_past=4))
        return build

    return DummyVecEnv([make_one(rank) for rank in range(n_envs)])

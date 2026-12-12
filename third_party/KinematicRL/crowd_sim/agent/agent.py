import numpy as np
from numpy.linalg import norm

from crowd_sim.common.types import FullState, ObservableState, ActionXY, ActionRot


class Agent:
    def __init__(self, config):
        """Base class for robot and human. Have the physical attributes of an agent."""
        common_config = config["common"]
        self.visible = common_config.get("visible")
        self.v_pref = common_config.get("v_pref")
        self.radius = common_config.get("radius")
        self.kinematics = common_config.get("kinematics")
        self.px = None
        self.py = None
        self.gx = None
        self.gy = None
        self.vx = None
        self.vy = None
        self.theta = None

    def sample_random_attributes(self):
        """
        Sample agent radius and v_pref attribute from certain distribution
        :return:
        """
        self.v_pref = np.random.uniform(self.v_pref * 0.5, self.v_pref * 1.5)

    def set(self, px, py, gx, gy, vx, vy, theta, radius=None, v_pref=None):
        self.px = px
        self.py = py
        self.gx = gx
        self.gy = gy
        self.vx = vx
        self.vy = vy
        self.theta = theta
        if radius is not None:
            self.radius = radius
        if v_pref is not None:
            self.v_pref = v_pref

    def get_observable_state(self):
        return ObservableState(self.px, self.py, self.vx, self.vy, self.radius)

    def get_full_state(self):
        return FullState(self.px, self.py, self.vx, self.vy, self.radius, self.gx, self.gy, self.v_pref, self.theta)

    def get_position(self):
        return self.px, self.py

    def set_position(self, position):
        self.px = position[0]
        self.py = position[1]

    def get_goal_position(self):
        return self.gx, self.gy

    def set_goal_position(self, goal):
        self.gx = goal[0]
        self.gy = goal[1]

    def get_velocity(self):
        return self.vx, self.vy

    def set_velocity(self, velocity):
        self.vx = velocity[0]
        self.vy = velocity[1]
    
    def get_theta(self):
        return self.theta

    def check_validity(self, action):
        if self.kinematics == "holonomic":
            assert isinstance(action, ActionXY)
        else:
            assert isinstance(action, ActionRot)

    def compute_position(self, action, delta_t):
        self.check_validity(action)
        if self.kinematics == "holonomic":
            px = self.px + action.vx * delta_t
            py = self.py + action.vy * delta_t
        else:
            px = self.px + np.cos(self.theta) * action.v * delta_t
            py = self.py + np.sin(self.theta) * action.v * delta_t
        return px, py

    def step(self, action, dt):
        """
        Perform an action and update the state
        For more precise simulation, we rewrite step() method in robot.
        """
        self.check_validity(action)
        self.px, self.py = self.compute_position(action, dt)
        if self.kinematics == "holonomic":
            self.vx = action.vx
            self.vy = action.vy
        else:
            theta = self.theta if self.theta > 0 else self.theta + 2 * np.pi
            theta += action.w * dt
            self.theta = np.arctan2(np.sin(theta), np.cos(theta))
            self.vx = action.v
            self.vy = action.w

    def goal_dist(self):
        return norm(np.array(self.get_position()) - self.get_goal_position())

    def reached_destination(self):
        return self.goal_dist() < self.radius

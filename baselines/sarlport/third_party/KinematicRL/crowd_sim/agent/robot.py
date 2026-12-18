import numpy as np
from copy import deepcopy

from .agent import Agent
from crowd_sim.common.sensors import sensor_factory
from crowd_sim.models.differential_drive.differential_drive_config import DifferentialDriveConfig
from crowd_sim.common.types import Holonomic, NonHolonomic, ActionRot, ActionXY, ObservableState


class Robot(Agent):
    def __init__(self, config):
        super().__init__(config)
        self.order = config["order"]
        if self.kinematics == "nonholonomic":
            self.v_max, self.w_max = DifferentialDriveConfig.CONTROL_UPPER_BOUND[0]
            self.a_max, self.alpha_max = DifferentialDriveConfig.CONTROL_UPPER_BOUND[1]
            self.constraint = NonHolonomic(self.v_max, self.w_max, self.a_max, self.alpha_max)
        else:
            self.vx_max = 0.7
            self.vy_max = 0.7
            self.a_max = 0.3
            self.constraint = Holonomic(self.vx_max, self.vy_max, self.a_max, self.a_max)
        self.a, self.alpha = 0.0, 0.0
        sensor_kwargs = deepcopy(config["sensor"])
        sensor_name = sensor_kwargs.pop("type")
        # initialize sensor
        self.sensor = sensor_factory[sensor_name](**sensor_kwargs)

    def _simulate_second_order(self, action, dt) -> list:
        """one-step lookahead of robot (**second-order**)
        :param action: [uv, uw] (accelerations)
        :param dt: sampling time
        :return next_state (list): [x,y,theta,v,w] for nonholonomic robot
        """
        # abuse notation and represent (v,w) as (vx,vy) for simplicity
        vx_c, vy_c = self.get_velocity()
        ax_d, ay_d = action
        vx_next = vx_c + ax_d * dt
        vy_next = vy_c + ay_d * dt
        vx_next, vy_next = np.clip([vx_next, vy_next], -np.array(self.constraint[:2]), np.array(self.constraint[:2]))
        action_ = ActionRot(vx_next, vy_next) if self.kinematics == "nonholonomic" else ActionXY(vx_next, vy_next)
        new_theta = self.theta
        if self.kinematics == "nonholonomic":
            new_theta += vy_next * dt
            new_theta = np.arctan2(np.sin(new_theta), np.cos(new_theta))
        elif self.kinematics == "holonomic":
            new_theta = np.arctan2(vy_next, vx_next)
        ret = [*self.compute_position(action_, dt), new_theta, vx_next, vy_next]
        return ret

    def step(self, action, dt):
        """Override the step method of parent class to provide a more
        accurate physical engine. When using differential drive,
        consider the change in angular velocity, ignore angular velocity
        for holonomic robots. Action is adjusted regardless of the use of `ConstrainActionWrapper`

        :param action: [v,w] for differential drive ; [vx,vy] for holonomic robot
        """
        if 1 == self.order:
            action = np.clip(action, -np.array(self.constraint[:2]), np.array(self.constraint[:2]))
            action = ActionRot(*action) if "nonholonomic" == self.kinematics else ActionXY(*action)
            super().step(action, dt)
        else:
            assert "nonholonomic" == self.kinematics
            action = np.clip(action, -np.array(self.constraint[2:]), np.array(self.constraint[2:]))
            ret = self._simulate_second_order(action, dt)
            self.a, self.alpha = action
            self.px, self.py = ret[:2]
            self.set_velocity(ret[-2:])
            self.theta = ret[2]

    def convert_to_first_order(self, second_order_actions, dt):
        first_order_actions = second_order_actions * dt + np.array(self.get_velocity())
        return np.clip(first_order_actions, -np.array(self.constraint[:2]), np.array(self.constraint[:2]))

    def get_observable_state(self):
        """For non-holonomic robot, (vx, vy) is interpreted as (v, w), but the state humans
        observe is still (vx, vy)
        """
        if self.kinematics == "nonholonomic" and self.theta is not None:
            return ObservableState(
                self.px, self.py, self.vx * np.cos(self.theta), self.vx * np.sin(self.theta), self.radius
            )
        else:
            return ObservableState(self.px, self.py, self.vx, self.vy, self.radius)

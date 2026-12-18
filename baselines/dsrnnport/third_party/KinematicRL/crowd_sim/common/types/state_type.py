import numpy as np
from typing import NamedTuple, List


class ObservableState(NamedTuple):
    px: float
    py: float
    vx: float
    vy: float
    radius: float

    @property
    def position(self):
        return (self.px, self.py)

    @property
    def velocity(self):
        return (self.vx, self.vy)

    def to_numpy(self):
        return np.array((self.px, self.py, self.vx, self.vy, self.radius))

    @classmethod
    def from_numpy(cls, human_state):
        return cls(*human_state)

    def __len__(self):
        return len(self.to_numpy())


class FullState(NamedTuple):
    px: float
    py: float
    vx: float
    vy: float
    radius: float
    gx: float
    gy: float
    v_pref: float
    theta: float

    @property
    def position(self):
        return (self.px, self.py)

    @property
    def velocity(self):
        return (self.vx, self.vy)

    @property
    def goal_position(self):
        return (self.gx, self.gy)

    def to_numpy(self):
        return np.concatenate((self.position, [self.theta], self.velocity, self.goal_position, [self.radius])).astype(
            np.float32
        )

    @classmethod
    def from_numpy(cls, self_state):
        radius, px, py, gx, gy, vx, vy, theta = self_state
        # ! hardcoding for v_pref
        return cls(px, py, vx, vy, radius, gx, gy, 1.0, theta)

    def __len__(self):
        return len(self.to_numpy())


class JointState(NamedTuple):
    self_state: FullState
    human_states: List[ObservableState]

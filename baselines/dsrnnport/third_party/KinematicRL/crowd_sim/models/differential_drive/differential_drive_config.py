import numpy as np

from ..base_config import BaseConfig


class DifferentialDriveConfig(BaseConfig):
    DT = 0.02
    CONTROL_SIZE = 2
    CONTROL_UPPER_BOUND = np.array([[1.0, np.pi], [0.3, 0.9]])
    CONTROL_LOWER_BOUND = np.array([[-1.0, -np.pi], [-0.3, -0.9]])

    def __init__(self, order):
        """
        :param int order: order of differential drive
        """
        assert order in [1, 2]
        self.ORDER = order
        self.STATE_SIZE = 3 if 1 == order else 5
        self.CONTROL_UPPER_BOUND = self.__class__.CONTROL_UPPER_BOUND
        self.CONTROL_LOWER_BOUND = self.__class__.CONTROL_LOWER_BOUND

    @classmethod
    def apply_profile(cls, profile: dict):
        cls.CONTROL_UPPER_BOUND = np.array(profile["control_upper_bound"])
        cls.CONTROL_LOWER_BOUND = np.array(profile["control_lower_bound"])

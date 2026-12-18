import numpy as np


class Lidar:
    def __init__(self, scan_range: float, fov: float):
        """
        :param scan_range: maximum distance for lidar
        :param fov: field of view in degrees
        """
        self.scan_range = scan_range
        self.fov = fov
        self.fov_rad = np.radians(self.fov)

    def scan(self, **kwargs):
        raise NotImplementedError()

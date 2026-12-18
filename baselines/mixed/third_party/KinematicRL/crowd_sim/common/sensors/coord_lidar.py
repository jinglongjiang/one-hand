import numpy as np

from .lidar import Lidar


class CoordinateLidar(Lidar):
    """
    Imaginary lidar obtaining agent-level information from 2-D point cloud
        Features: can go through obstacles
    """

    def __init__(self, scan_range, fov):
        super().__init__(scan_range, fov)

    def scan(self, self_pos: np.ndarray, self_theta: float, human_pos: np.ndarray) -> np.ndarray:
        """
        Judge whether given list of humans are observable based on
            euclidean distance and field of view.

        :param self_pos: current sensor position, expected shape (2,) for px, py
        :param self_theta: current sensor orientation (heading) in radians
        :param human_pos: positions for all humans, shape (#humans, 2)
        :return mask: indicator of valid entries in the first dimension
        """
        # 1. distance mask
        rel_positions = human_pos - self_pos
        distances = np.linalg.norm(rel_positions, axis=-1)
        dist_mask = distances <= self.scan_range
        # 2. fov mask
        angles_to_humans = np.arctan2(rel_positions[:, 1], rel_positions[:, 0])
        rel_angles = angles_to_humans - self_theta
        rel_angles = (rel_angles + np.pi) % (2 * np.pi) - np.pi
        fov_mask = np.abs(rel_angles) <= (self.fov_rad / 2.0)

        return dist_mask & fov_mask

    def __str__(self):
        return "CoordinateLidar"

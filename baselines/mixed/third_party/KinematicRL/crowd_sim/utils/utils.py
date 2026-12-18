import numpy as np


class KalmanFilter:
    def __init__(self, init_human_state, dt):
        self.dt = dt
        self.A = np.eye(4) + np.eye(N=4, k=2) * dt
        self.Q = np.eye(4) * 0.1
        # measurement noise covariance
        self.R = np.eye(2) * 0.5
        # initial covariance estimate
        self.P = np.eye(4) * 1
        # compression matrix with shape (compressed,original)
        self.H = np.eye(2, 4)
        self.x_hat = init_human_state

    def predict(self):
        self.x_hat = self.x_hat @ self.A.T
        self.P = self.A @ self.P @ self.A.T + self.Q

    def update(self, measurements):
        # measurements with shape (num_humans, 2)
        y_tilde = measurements - self.x_hat @ self.H.T  # (num_humans, 2)
        S = self.H @ self.P @ self.H.T + self.R
        K = self.P @ self.H.T @ np.linalg.inv(S)
        self.x_hat += y_tilde @ K.T
        self.P -= K @ self.H @ self.P

    def get_position_estimate(self):
        return self.x_hat[:, :2].copy()

    def get_state_estimate(self):
        return self.x_hat.copy()


def point_to_segment_dist(x1, y1, x2, y2, x3, y3):
    """
    Calculate the closest distance between point(x3, y3) and a line segment with two endpoints (x1, y1), (x2, y2)

    """
    px = x2 - x1
    py = y2 - y1

    if px == 0 and py == 0:
        return np.linalg.norm((x3 - x1, y3 - y1))

    u = ((x3 - x1) * px + (y3 - y1) * py) / (px * px + py * py)

    if u > 1:
        u = 1
    elif u < 0:
        u = 0

    # (x, y) is the closest point to (x3, y3) on the line segment
    x = x1 + u * px
    y = y1 + u * py

    return np.linalg.norm((x - x3, y - y3))


def normalize_angle(angles: np.ndarray):
    """
    :return normalized_angle: the normalized angle in [-pi, pi]
    """
    return np.arctan2(np.sin(angles), np.cos(angles))


def human_robot_pos_diff(x: np.ndarray, h_x: np.ndarray):
    """
    state difference between robot and human

    :param x: state of robot (x, y, theta)
        shape (batch, horizon, state_size) or (horizon, state_size)
    :param h_x: state of human (x, y)
        shape (batch, horizon, 2 * #humans)
    :return diff: position difference between robot and human
        shape (batch, horizon, #humans, 2)
    """
    if len(x.shape) == 3:
        x = x[:, :, np.newaxis, :2]  # add dimension to match the number of humans
    elif len(x.shape) == 2:
        x = x[:, np.newaxis, :2]
    else:
        raise ValueError("Invalid shape for robot state!")
    h_x = h_x.reshape(*h_x.shape[:-1], -1, 2)  # extract the position of each human
    return x - h_x


def pos_goal_diff(x: np.ndarray, g_x: np.ndarray):
    """
    state difference between current state and goal

    :param x: state of robot (x, y, theta)
        shape (batch, horizon, state_size) or (horizon, state_size)
    :param h_x: goal of robot
        shape (batch, horizon, state_size)
    :return diff: state difference with angle normalized
    """
    diff = x - g_x
    diff[..., -1] = normalize_angle(diff[..., -1])
    return diff

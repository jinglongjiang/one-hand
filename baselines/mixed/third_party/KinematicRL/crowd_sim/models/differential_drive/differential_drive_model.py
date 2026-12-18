import numpy as np

from ..base_model import BaseModel
from .differential_drive_config import DifferentialDriveConfig


class FirstOrderDifferentialDrive(BaseModel):
    """Differential Drive Model (first order)"""

    def __init__(self, config: DifferentialDriveConfig):
        super().__init__()
        assert 1 == config.ORDER, "Setting first order model with second order config"
        self.dt = config.DT

    def predict_next_state(self, curr_x, u):
        """
        predict next state using the true dynamics model

        Args:
            curr_x (numpy.ndarray): current state, shape (batch, state_size)
            u (numpy.ndarray): input, shape (batch, control_size) or (control_size, )
        Returns:
            next_x (numpy.ndarray): next state, shape (batch, state_size)
        """
        x_dot = self.x_dot(curr_x, u)
        return x_dot * self.dt + curr_x

    def x_dot(self, curr_x, u):
        """
        compute x dot with true dynamics

        Args:
            curr_x (numpy.ndarray): current state, shape(batch, state_size, )
            u (numpy.ndarray): input, shape (batch, input_size, ) or (input_size, )
        Returns:
            x_dot (numpy.ndarray): next state, shape (batch, state_size, )
        """
        return np.stack((u[:, 0] * np.cos(curr_x[:, -1]), u[:, 0] * np.sin(curr_x[:, -1]), u[:, 1]), axis=1)

    @staticmethod
    def calc_f_x(xs, us, dt):
        """
        Gradient of model with respect to the state in batch form

        Args:
            xs (numpy.ndarray): state, shape(batch, pred_len+1, state_size)
            us (numpy.ndarray): input, shape(batch, pred_len, input_size,)
        Return:
            f_x (numpy.ndarray): gradient of model with respect to x,
                shape(batch, pred_len, state_size, state_size)
        Notes:
            This should be discrete form !!
        """
        # get size
        batch, _, state_size = xs.shape
        _, pred_len, _ = us.shape

        f_x = np.zeros((batch, pred_len, state_size, state_size))
        f_x[..., 0, 2] = -np.sin(xs[..., 2]) * us[..., 0]
        f_x[..., 1, 2] = np.cos(xs[..., 2]) * us[..., 0]

        return f_x * dt + np.eye(state_size)  # to discrete form

    @staticmethod
    def calc_f_u(xs, us, dt):
        """Gradient of model with respect to the input in batch form

        Args:
            xs (numpy.ndarray): state, shape(batch, pred_len+1, state_size)
            us (numpy.ndarray): input, shape(batch, pred_len, input_size,)
        Return:
            f_u (numpy.ndarray): gradient of model with respect to x,
                shape(batch, pred_len, state_size, input_size)
        Notes:
            This should be discrete form !!
        """
        # get size
        batch, _, state_size = xs.shape
        _, pred_len, input_size = us.shape

        f_u = np.zeros((batch, pred_len, state_size, input_size))
        f_u[..., 0, 0] = np.cos(xs[..., 2])
        f_u[..., 1, 0] = np.sin(xs[..., 2])
        f_u[..., 2, 1] = 1.0

        return f_u * dt  # to discrete form

    @staticmethod
    def calc_f_xx(xs, us, dt):
        """
        Hessian of model with respect to the state in batch form

        Args:
            xs (numpy.ndarray): state, shape(pred_len+1, state_size)
            us (numpy.ndarray): input, shape(pred_len, input_size,)

        Return:
            f_xx (numpy.ndarray): gradient of model with respect to x,
                shape(pred_len, state_size, state_size, state_size)
        """
        # get size
        (_, state_size) = xs.shape
        (pred_len, _) = us.shape

        f_xx = np.zeros((pred_len, state_size, state_size, state_size))

        f_xx[:, 0, 2, 2] = -np.cos(xs[:, 2]) * us[:, 0]
        f_xx[:, 1, 2, 2] = -np.sin(xs[:, 2]) * us[:, 0]

        return f_xx * dt

    @staticmethod
    def calc_f_ux(xs, us, dt):
        """
        Hessian of model with respect to state and input in batch form

        Args:
            xs (numpy.ndarray): state, shape(pred_len+1, state_size)
            us (numpy.ndarray): input, shape(pred_len, input_size,)

        Return:
            f_ux (numpy.ndarray): gradient of model with respect to x,
                shape(pred_len, state_size, input_size, state_size)
        """
        # get size
        (_, state_size) = xs.shape
        (pred_len, input_size) = us.shape

        f_ux = np.zeros((pred_len, state_size, input_size, state_size))

        f_ux[:, 0, 0, 2] = -np.sin(xs[:, 2])
        f_ux[:, 1, 0, 2] = np.cos(xs[:, 2])

        return f_ux * dt

    @staticmethod
    def calc_f_uu(xs, us, dt):
        """
        Hessian of model with respect to input in batch form

        Args:
            xs (numpy.ndarray): state, shape(pred_len+1, state_size)
            us (numpy.ndarray): input, shape(pred_len, input_size,)

        Return:
            f_uu (numpy.ndarray): gradient of model with respect to x,
                shape(pred_len, state_size, input_size, input_size)
        """
        # get size
        (_, state_size) = xs.shape
        (pred_len, input_size) = us.shape

        f_uu = np.zeros((pred_len, state_size, input_size, input_size))

        return f_uu * dt


class SecondOrderDifferentialDrive(BaseModel):
    """Differential Drive Model (second order)"""

    def __init__(self, config: DifferentialDriveConfig):
        super().__init__()
        assert 2 == config.ORDER, "Setting second order model with first order config"
        self.dt = config.DT

    def predict_next_state(self, curr_x, u):
        """predict next state

        Args:
            curr_x (numpy.ndarray): current state, shape (batch,state size)
            u (numpy.ndarray): input, shape (batch, control size)
        Returns:
            next_x (numpy.ndarray): next state, shape (batch, state size)
        """
        x_dot = self.x_dot(curr_x, u)  # (batch, state)
        next_x = x_dot * self.dt + curr_x
        return next_x

    def x_dot(self, curr_x, u):
        """compute x dot
        Args:
            curr_x (numpy.ndarray): current state, shape(batch, state_size, )
            u (numpy.ndarray): input, shape(batch, input_size, )
        Returns:
            x_dot (numpy.ndarray): next state, shape(batch, state_size, )
        """
        x_dot = np.stack(
            [
                curr_x[:, -2] * np.cos(curr_x[:, -3]),
                curr_x[:, -2] * np.sin(curr_x[:, -3]),
                curr_x[:, -1],
                u[:, 0],
                u[:, 1],
            ],
            axis=1,
        )
        return x_dot

    @staticmethod
    def calc_f_x(xs, us, dt):
        """gradient of model with respect to the state in batch form
        Args:
            xs (numpy.ndarray): state, shape(batch, pred_len+1, state_size)
            us (numpy.ndarray): input, shape(batch, pred_len, input_size,)
        Return:
            f_x (numpy.ndarray): gradient of model with respect to x,
                shape(batch, pred_len, state_size, state_size)
        Notes:
            This should be discrete form !!
        """
        batch, _, state_size = xs.shape
        _, horizon, _ = us.shape
        f_x = np.zeros((batch, horizon, state_size, state_size))
        f_x[..., 0, 2] = -xs[..., 3] * np.sin(xs[..., 2])
        f_x[..., 1, 2] = xs[..., 3] * np.cos(xs[..., 2])
        f_x[..., 0, 3] = np.cos(xs[..., 2])
        f_x[..., 1, 3] = np.sin(xs[..., 2])
        f_x[..., 2, -1] = 1.0

        return f_x * dt + np.eye(state_size)  # to discrete form

    @staticmethod
    def calc_f_u(xs, us, dt):
        """gradient of model with respect to the input in batch form
        Args:
            xs (numpy.ndarray): state, shape(batch, pred_len+1, state_size)
            us (numpy.ndarray): input, shape(batch, pred_len, input_size,)
        Return:
            f_u (numpy.ndarray): gradient of model with respect to x,
                shape(batch, pred_len, state_size, input_size)
        Notes:
            This should be discrete form !!
        """
        batch, _, state_size = xs.shape
        _, horizon, control_size = us.shape
        f_u = np.zeros((batch, horizon, state_size, control_size))
        f_u[..., 3, 0] = 1.0
        f_u[..., 4, 1] = 1.0

        return f_u * dt

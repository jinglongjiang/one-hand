import numpy as np
from numpy.linalg import norm

from .base_cost import BaseCost
from crowd_sim.utils.utils import human_robot_pos_diff, pos_goal_diff
from crowd_sim.models.differential_drive.differential_drive_config import DifferentialDriveConfig


class GoalCost(BaseCost):
    def __init__(self, goal_weights: np.ndarray):
        super().__init__()
        self.goal_weights = goal_weights
        # normalization of goal distance
        self.normalization = np.array([[[1.0]]])

    def cost(self, x, g_x):
        """
        goal cost function

        :param x: state, shape (batch_size, pred_len, state_size)
        :param g_x: goal state, shape (batch_size, pred_len, state_size)
        :return goal_cost: shape (batch_size, )
        """
        diff = pos_goal_diff(x, g_x)
        self.normalization = np.max(np.abs(diff), axis=(1, 2), keepdims=True)
        diff = diff / self.normalization
        goal_cost = np.sum(diff**2 * np.diag(self.goal_weights), axis=-1)
        return np.sum(goal_cost, axis=-1)

    def gradient(self, x, g_x):
        """
        :return: goal gradient with shape (batch, horizon, state_dims)
        """
        goal_diff = pos_goal_diff(x, g_x) / self.normalization  # (batch, horizon, state_dims)
        goal_grad = 2.0 * goal_diff * np.diag(self.goal_weights)
        return goal_grad

    def hessian(self, x):
        """
        :return: goal hessian matrix with shape (batch, horizon, state_dims, state_dims)
        """
        # x shape (batch, pred_len, state_dims)
        l_xx_goal = 2.0 / self.normalization * self.goal_weights
        l_xx_goal = np.tile(l_xx_goal[:, None, :, :], (1, x.shape[1], 1, 1))
        return l_xx_goal


class HumanCost(BaseCost):
    def __init__(self, human_weight: float, safety_buffer: float):
        super().__init__()
        self.human_weight = human_weight
        self.safety_buffer = safety_buffer

    def cost(self, x, h_x):
        """
        position cost function

        :param x: state, shape (batch_size, pred_len, state_size)
        :param g_x: goal state, shape (batch_size, pred_len, state_size)
        :return goal_cost: shape (batch_size, horizon, )
        """
        diff = human_robot_pos_diff(x, h_x)
        dist = norm(diff, axis=-1)  # (batch, horizon, #humans)
        mask = np.maximum(0.0, self.safety_buffer - dist)
        human_cost = np.sum(mask**2, axis=-1)  # sum over number of humans
        return self.human_weight * np.sum(human_cost, axis=-1)

    def gradient(self, x, h_x):
        """
        :return: human gradient with shape (batch, horizon, 2), last dimension contains
            (px, py) and need to be aligned with state gradient
        """
        human_diff = human_robot_pos_diff(x, h_x)
        dist = norm(human_diff, axis=-1, keepdims=True)  # (batch, horizon, #humans, 1)
        safety_cost = -2.0 * np.maximum(0.0, self.safety_buffer - dist) / (dist + 1e-6)  # (batch, horizon, #humans, 2)
        human_grad = np.einsum("bhks, bhks->bhs", safety_cost, human_diff) * self.human_weight
        return human_grad

    def hessian(self, x, h_x):
        """
        :return: human hessian matrix with shape (batch, horizon, 2, 2), last dimension contains
            (px, py) and need to be aligned with state hessian
        """
        human_diff = human_robot_pos_diff(x, h_x)
        dist = norm(human_diff, axis=-1, keepdims=True)
        dist_2 = dist**2
        mask = (dist < self.safety_buffer).astype(float)  # (batch, horizon, #humans, 1)
        outer_prod = np.einsum("bhks, bhkt->bhkts", human_diff, human_diff)
        term1 = np.einsum("bhkp, bhkts->bhkts", mask / (dist_2 + 1e-6), outer_prod)
        dist = dist[..., None]
        frac = (outer_prod / dist - dist) / dist_2[..., None]
        term2 = np.maximum(0.0, self.safety_buffer - dist) * frac
        l_xx_human = 2.0 * self.human_weight * (term1 + term2)
        l_xx_human = np.sum(l_xx_human, axis=2)
        return l_xx_human


class ControlCost(BaseCost):
    def __init__(self, control_weights: np.ndarray):
        super().__init__()
        self.control_weights = control_weights

    def cost(self, u):
        """
        penalize control signal to minimize control effort

        :param u: control signal with shape (batch_size, pred_len, control_size)
        :return control_cost: shape (batch_size, horizon, )
        """
        control_cost = (u**2) * np.diag(self.control_weights)
        return np.sum(np.sum(control_cost, axis=-1), axis=-1)

    def gradient(self, u):
        """
        :return: gradient with shape (batch, horizon, control_dims)
        """
        return 2.0 * u * np.diag(self.control_weights)

    def hessian(self, u):
        """
        :return: hessian matrix with shape (batch, horizon, control_dims, control_dims)
        """
        batch, horizon, _ = u.shape
        return np.tile(2.0 * self.control_weights, (batch, horizon, 1, 1))


class TerminalCost(BaseCost):
    def __init__(self, state_dims):
        super().__init__()
        self.state_dims = state_dims

    def cost(self, terminal_x):
        """
        :return: terminal cost with shape (batch, 1)
        """
        return np.zeros((terminal_x.shape[0], 1))

    def gradient(self, terminal_x):
        return np.zeros((terminal_x.shape[0], 1, self.state_dims))

    def hessian(self, terminal_x):
        return np.zeros((terminal_x.shape[0], 1, self.state_dims, self.state_dims))


class DifferentialDriveNavCostConfig:
    def __init__(self, model_config: DifferentialDriveConfig, safety_buffer: float, ilqr_weights: dict):
        self.state_dims = model_config.STATE_SIZE
        self.control_dims = model_config.CONTROL_SIZE
        order = model_config.ORDER

        self.first_order_goal_weights = np.diag(ilqr_weights["first_order_goal_weights"])
        self.second_order_goal_weights = np.diag(ilqr_weights["second_order_goal_weights"])
        self.first_order_control_weights = np.diag(ilqr_weights["first_order_control_weights"])
        self.second_order_control_weights = np.diag(ilqr_weights["second_order_control_weights"])
        self.human_weight = ilqr_weights["human_weight"]

        self.goal_weights = self.first_order_goal_weights if 1 == order else self.second_order_goal_weights
        self.control_weights = self.first_order_control_weights if 1 == order else self.second_order_control_weights
        self.safety_buffer = safety_buffer

        """ different parts for controller cost """
        self.goal_cost = GoalCost(self.goal_weights)
        self.human_cost = HumanCost(self.human_weight, self.safety_buffer)
        self.control_cost = ControlCost(self.control_weights)
        self.terminal_cost = TerminalCost(self.state_dims)

    def cost(self, pred_xs, curr_u, g_xs, pred_human_pos):
        """
        calculate the cost of input samples

        Args:
            pred_xs: shape(batch, pred_len + 1, state_size), predicted robot states
            curr_u: shape(batch, pred_len, control_size), current control signal
            g_xs: shape(batch, pred_len+1, state_size), goal states
            pred_human_pos: shape (batch, pred_len+1, 2*#humans)
        Returns:
            costs: shape (batch, )
        """
        # four parts of cost: distance, humans, control
        goal_cost = self.goal_cost.cost(pred_xs[:, 1:-1], g_xs[:, 1:-1])
        human_cost = self.human_cost.cost(pred_xs[:, 1:-1], pred_human_pos[:, 1:-1])
        control_cost = self.control_cost.cost(curr_u)
        # currently terminal cost is disabled
        costs = goal_cost + human_cost + control_cost
        return costs

    def cost_gradient_hessian(self, pred_xs, curr_u, g_xs, pred_human_pos):
        """
        calculate gradient and hessian of model and cost fn

        Args:
            pred_xs (numpy.ndarray): predicted traj, shape (batch, pred_len+1, state_size)
            curr_u: shape(batch, pred_len, control_size), current control signal
            g_xs (numpy ndarray): goal position, shape (batch, pred_len+1, state_size)
            pred_human_pos (numpy.ndarray): predicted human trajectory, shape (batch, pred_len+1, 2 * #humans)
        Returns:
            l_x (numpy.ndarray): gradient of cost,
                shape(batch, pred_len+1, state_size)
            l_xx (numpy.ndarray): hessian of cost,
                shape(batch, pred_len+1, state_size, state_size)
            l_u (numpy.ndarray): gradient of cost,
                shape(batch, pred_len, input_size)
            l_uu (numpy.ndarray): hessian of cost,
                shape(batch, pred_len, input_size, input_size)
            l_ux (numpy.ndarray): hessian of cost,
                shape(batch, pred_len, input_size, state_size)
        """
        # l_x.shape = (batch, pred_len+1, state_size), omit terminal cost
        pred_xs_stage = pred_xs[:, :-1]
        g_xs_stage = g_xs[:, :-1]
        pred_human_pos_stage = pred_human_pos[:, :-1]
        """ gradient w.r.t state """
        goal_grad = self.goal_cost.gradient(pred_xs_stage, g_xs_stage)
        human_grad = self.human_cost.gradient(pred_xs_stage, pred_human_pos_stage)
        # add zero for other dimensions
        padding = goal_grad.shape[-1] - human_grad.shape[-1]
        padding_arr = [[0, 0], [0, 0]] + [[0, padding] for _ in range(len(goal_grad.shape) - 2)]
        human_grad = np.pad(human_grad, padding_arr, mode="constant", constant_values=0.0)
        l_x = goal_grad + human_grad
        l_x = np.concatenate((l_x, np.zeros((l_x.shape[0], 1, self.state_dims))), axis=1)

        """ gradient w.r.t control """
        l_u = self.control_cost.gradient(curr_u)
        """ hessian w.r.t state """
        goal_hessian = self.goal_cost.hessian(pred_xs_stage)
        human_hessian = self.human_cost.hessian(pred_xs_stage, pred_human_pos_stage)
        # add zero for other dimensions
        padding = goal_hessian.shape[-1] - human_hessian.shape[-1]
        padding_arr = [[0, 0], [0, 0]] + [[0, padding] for _ in range(len(goal_hessian.shape) - 2)]
        human_hessian = np.pad(human_hessian, padding_arr, mode="constant", constant_values=0.0)
        l_xx = goal_hessian + human_hessian
        l_xx = np.concatenate((l_xx, np.zeros((l_xx.shape[0], 1, self.state_dims, self.state_dims))), axis=1)

        """ hessian w.r.t control """
        l_uu = self.control_cost.hessian(curr_u)
        """ hessian w.r.t both state and control """
        ux_shape = curr_u.shape[:2] + (self.control_dims, self.state_dims)
        l_ux = np.zeros(ux_shape)
        return l_x, l_xx, l_u, l_uu, l_ux

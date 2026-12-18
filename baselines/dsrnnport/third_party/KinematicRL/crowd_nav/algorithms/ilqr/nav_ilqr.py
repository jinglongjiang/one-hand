import logging
import numpy as np
import gymnasium as gym
from typing import Union
from stable_baselines3.common.vec_env import VecEnv

from crowd_nav.utils.utils import is_psd
from .costs.differential_drive_nav_cost import DifferentialDriveNavCostConfig
from crowd_sim.models.differential_drive.differential_drive_config import DifferentialDriveConfig
from crowd_sim.models.differential_drive.differential_drive_model import (
    FirstOrderDifferentialDrive,
    SecondOrderDifferentialDrive,
)


class NaviLQR:
    """Maximum Entropy Solver for optimal control"""

    def __init__(
        self,
        n_envs: int,
        model_config: DifferentialDriveConfig,
        cost_config: DifferentialDriveNavCostConfig,
        ilqr_config: dict,
    ):
        self.model_config = model_config
        self.model_config.CONTROL_LOWER_BOUND
        self.order = model_config.ORDER
        self.control_size = model_config.CONTROL_SIZE
        self.control_dt = model_config.DT
        self.state_size = model_config.STATE_SIZE
        # configuration for iLQR
        self.max_iters = ilqr_config.get("max_iters")
        self.init_mu = ilqr_config.get("init_mu")
        self.mu_min = ilqr_config.get("mu_min")
        self.mu_max = ilqr_config.get("mu_max")
        self.init_delta = ilqr_config.get("init_delta")
        self.threshold = ilqr_config.get("threshold")
        self.horizon = ilqr_config.get("horizon")

        self.n_envs = n_envs
        self.prev_sol = np.zeros((self.n_envs, self.horizon, self.control_size))

        # cost configuration (along with gradient calculations)
        self.cost_fn = cost_config
        # model configuration
        model_class = FirstOrderDifferentialDrive if 1 == self.order else SecondOrderDifferentialDrive
        self.model = model_class(model_config)

    def reinitialize(self, index: Union[int, None, list[bool]] = None):
        """
        Reset previous solution of given env index

        Args:
            index (int | None | list[bool]): the index of environment to reset, if None,
                reset all previous solutions in batch
        """
        if index is None:
            self.prev_sol.fill(0)
        else:
            self.prev_sol[index] = 0.0

    def predict(
        self,
        curr_x: np.ndarray,
        g_xs: np.ndarray,
        env: Union[VecEnv, gym.Env],
        deterministic: bool = True,
        return_distribution: bool = True,
    ):
        """
        Calculate the optimal sequence of control in batch

        Args:
            curr_x (numpy.ndarray): current state, shape(batch, state_size, )
            g_xs (numpy.ndarray): goal trajectory, shape(batch, state_size, )
        Returns:
            mean, cov: parameters for the Gaussian, both with shape (batch, horizon, control_dims)
        Note:
            returning only when all actions are obtained for environments in the batch,
            this is a synchronous function that might degrade the performance of asynchronous multiprocessing
        """
        batch = curr_x.shape[0]
        curr_idx = np.arange(batch)
        new_idx = np.ones(batch, dtype=bool)
        # change g_xs shape to (batch, pred_len + 1, state_size)
        g_xs = np.tile(g_xs[:, None, :], (1, self.horizon + 1, 1))
        sol = self.prev_sol.copy()
        converged = np.zeros(batch, dtype=bool)
        changed = np.ones(batch, dtype=bool)
        action = None
        Q_uu_inv = np.empty((batch, self.control_size))  # diagonal gaussian
        self.mu = np.array([self.init_mu] * batch)
        self.delta = np.array([self.init_delta] * batch)

        # line search param
        alphas = 1.1 ** (-np.arange(10) ** 2)

        # first forward to declare local variables
        pred_xs, cost, f_x, f_u, l_x, l_xx, l_u, l_uu, l_ux = self._ilqr_forward_pass(curr_x, g_xs, sol, env)
        for _ in range(self.max_iters):
            if all(converged) or len(curr_idx) == 0:
                break
            if any(~new_idx):
                pred_xs, cost, f_x, f_u, l_x, l_xx, l_u, l_uu, l_ux = (
                    arr[new_idx] for arr in (pred_xs, cost, f_x, f_u, l_x, l_xx, l_u, l_uu, l_ux)
                )
            # forward
            if any(changed):  # Note: this is a synchronous behavior
                (
                    pred_xs[changed],
                    cost[changed],
                    f_x[changed],
                    f_u[changed],
                    l_x[changed],
                    l_xx[changed],
                    l_u[changed],
                    l_uu[changed],
                    l_ux[changed],
                ) = self._ilqr_forward_pass(
                    curr_x[curr_idx[changed]],
                    g_xs[curr_idx[changed]],
                    sol[curr_idx[changed]],
                    env,
                    env_idx=curr_idx[changed],
                )
            mask = np.array([False] * len(cost))
            inc_reg = None
            try:
                # backward
                k, K, Q_uu_inv[curr_idx] = self._ilqr_backward_pass(f_x, f_u, l_x, l_xx, l_u, l_uu, l_ux, env_idx=curr_idx)
                new_idx = np.ones(len(curr_idx), dtype=bool)
                searched_idx = np.zeros(len(curr_idx), dtype=bool)
                changed = np.zeros(len(curr_idx), dtype=bool)
                # line search
                for alpha in alphas:
                    now_idx = new_idx & ~searched_idx
                    if all(~now_idx):
                        break
                    tmp_idx = curr_idx[now_idx]
                    new_pred_xs, new_pred_human_pos, new_sol = self._calc_input(
                        k[now_idx], K[now_idx], pred_xs[now_idx], sol[tmp_idx], alpha, env, env_idx=tmp_idx
                    )
                    new_cost = self.cost_fn.cost(new_pred_xs, new_sol, g_xs[tmp_idx], new_pred_human_pos)
                    mask = new_cost < cost[now_idx]
                    inc_reg = tmp_idx[~mask]
                    prev = now_idx.copy()
                    for idx in np.where(mask)[0]:
                        env_idx = tmp_idx[idx]
                        if np.abs((cost[prev][idx] - new_cost[idx]) / cost[prev][idx]) < self.threshold:
                            converged[env_idx] = True
                            new_idx &= np.isin(curr_idx, env_idx, invert=True)
                        cost[prev][idx] = new_cost[idx]
                        pred_xs[prev][idx] = new_pred_xs[idx]
                        sol[env_idx] = new_sol[idx]
                        # decrease regularization term
                        self.delta[env_idx] = min(1.0, self.delta[env_idx]) / self.init_delta
                        self.mu[env_idx] *= self.delta[env_idx]
                        if self.mu[env_idx] <= self.mu_min:
                            self.mu[env_idx] = 0.0
                        searched_idx[idx] = True
                        changed[idx] = True
            except np.linalg.LinAlgError as e:
                # non-PSD Q_uu, try again with a bigger regularization term
                logging.warning(f"No ans: {e}")
            for env_idx in inc_reg:
                # increase regularization term
                self.delta[env_idx] = max(1.0, self.delta[env_idx]) * self.init_delta
                self.mu[env_idx] = max(self.mu_min, self.mu[env_idx] * self.delta[env_idx])
                if self.mu[env_idx] >= self.mu_max:
                    new_idx &= np.isin(curr_idx, env_idx, invert=True)
            curr_idx = curr_idx[new_idx]
            changed = changed[new_idx]

        # update prev sol
        self.prev_sol[:, :-1] = sol[:, 1:]
        self.prev_sol[:, -1] = sol[:, -1]  # last use the terminal input
        # returning mean
        action = []
        if not deterministic:
            for b in range(batch):
                if is_psd(Q_uu_inv[b]):
                    action.append(np.random.multivariate_normal(sol[b, 0], Q_uu_inv[b]))
                else:
                    action.append(sol[b, 0])
        else:
            action = sol[:, 0]

        action = np.clip(
            action,
            self.model_config.CONTROL_LOWER_BOUND[self.order - 1],
            self.model_config.CONTROL_UPPER_BOUND[self.order - 1],
        )
        if return_distribution:
            return action, Q_uu_inv
        else:
            return action

    def _ilqr_forward_pass(self, curr_x, g_xs, sol, env: Union[VecEnv, gym.Env], env_idx=None):
        """
        Forward step of iLQR

        Args:
            curr_x (numpy.ndarray): current state, shape(batch, state_size, )
            g_xs (numpy.ndarray): goal trajectory, shape(batch, pred_len+1, state_size)
            sol (numpy.ndarray): solutions, shape(batch, pred_len, input_size)
            env (gym.Env): outside environment, provide access to `predict_human_traj`
            env_idx (list[int] | None): indices of the environment where the method is called
        Returns:
            f_x (numpy.ndarray): gradient of model with respecto to state,
                shape(pred_len, state_size, state_size)
            f_u (numpy.ndarray): gradient of model with respecto to input,
                shape(pred_len, state_size, input_size)
            l_x (numpy.ndarray): gradient of cost with respecto to state,
                shape(pred_len+1, state_size)
            l_u (numpy.ndarray): gradient of cost with respecto to input,
                shape(pred_len, input_size)
            l_xx (numpy.ndarray): hessian of cost with respecto to state,
                shape(pred_len+1, state_size, state_size)
            l_uu (numpy.ndarray): hessian of cost with respecto to input,
                shape(pred_len+1, input_size, input_size)
            l_ux (numpy.ndarray): hessian of cost with respect
                to state and input, shape(pred_len, input_size, state_size)
        """
        # simulate forward using the current control trajectory
        pred_xs = self.model.predict_traj(curr_x, sol)  # shape (batch, pred_len + 1, state_size)
        if isinstance(env, VecEnv):
            pred_human_pos = np.array(
                env.env_method("predict_human_traj_constant", self.horizon, self.control_dt, indices=env_idx)
            )
        else:
            pred_human_pos = env.predict_human_traj_constant(self.horizon, self.control_dt)[None, ...]

        # check costs
        cost = self.cost_fn.cost(pred_xs, sol, g_xs, pred_human_pos)
        # f_x shape (batch, horizon, state, state), f_u shape (batch, horizon, state, control)
        f_x = self.model.calc_f_x(pred_xs[:, :-1], sol, self.control_dt)
        f_u = self.model.calc_f_u(pred_xs[:, :-1], sol, self.control_dt)

        # gradint of costs
        l_x, l_xx, l_u, l_uu, l_ux = self.cost_fn.cost_gradient_hessian(pred_xs, sol, g_xs, pred_human_pos)

        return pred_xs, cost, f_x, f_u, l_x, l_xx, l_u, l_uu, l_ux

    def _ilqr_backward_pass(self, f_x, f_u, l_x, l_xx, l_u, l_uu, l_ux, env_idx):
        """
        Backward step of iLQR

        Args:
            f_x (numpy.ndarray): gradient of model with respecto to state,
                shape(batch, pred_len+1, state_size, state_size)
            f_u (numpy.ndarray): gradient of model with respecto to input,
                shape(batch, pred_len, state_size, input_size)
            l_x (numpy.ndarray): gradient of cost with respecto to state,
                shape(batch, pred_len+1, state_size)
            l_u (numpy.ndarray): gradient of cost with respecto to input,
                shape(batch, pred_len, input_size)
            l_xx (numpy.ndarray): hessian of cost with respecto to state,
                shape(batch, pred_len+1, state_size, state_size)
            l_uu (numpy.ndarray): hessian of cost with respecto to input,
                shape(batch, pred_len, input_size, input_size)
            l_ux (numpy.ndarray): hessian of cost with respect
                to state and input, shape(batch, pred_len, input_size, state_size)
            env_idx (list[int] | None): indices of environments to consider
        Returns:
            k (numpy.ndarray): gain, shape(batch, pred_len, input_size)
            K (numpy.ndarray): gain, shape(batch, pred_len, input_size, state_size)
            Q_uu_inv (numpy.ndarray): curvature of the Q function, used as the covariance for stochastic actions
                shape (batch, input_size, input_size), currently returning (batch, input_size)
                for diagonal gaussian distribution
        """
        # get size
        batch, _, state_size, _ = f_x.shape

        # initialize
        V_x = l_x[:, -1]
        V_xx = l_xx[:, -1]
        Q_uu_inv = None
        k = np.zeros((batch, self.horizon, self.control_size))
        K = np.zeros((batch, self.horizon, self.control_size, state_size))

        for t in range(self.horizon - 1, -1, -1):
            # get Q val
            Q_x, Q_u, Q_xx, Q_ux, Q_uu = self._Q(
                f_x[:, t], f_u[:, t], l_x[:, t], l_u[:, t], l_xx[:, t], l_ux[:, t], l_uu[:, t], V_x, V_xx, env_idx
            )
            if 0 == t:
                Q_uu_inv = np.linalg.inv(Q_uu)
                # only use the diagonal std
                Q_uu_inv = np.diagonal(Q_uu_inv, axis1=-2, axis2=-1)
            k[:, t] = -np.linalg.solve(Q_uu, Q_u)
            K[:, t] = -np.linalg.solve(Q_uu, Q_ux)
            # update V_x val
            V_x = Q_x + np.einsum("bji,bj->bi", K[:, t], Q_u) + np.einsum("bji,bj->bi", Q_ux, k[:, t])
            V_x += np.einsum("bji,bjk,bk->bi", K[:, t], Q_uu, k[:, t])
            # update V_xx val
            V_xx = Q_xx + np.einsum("bji,bjk,bkl->bil", K[:, t], Q_uu, K[:, t])
            V_xx += np.einsum("bji,bjk->bik", K[:, t], Q_ux) + np.einsum("bji,bjk->bik", Q_ux, K[:, t])
            V_xx = 0.5 * (V_xx + V_xx.transpose(0, 2, 1))  # to maintain symmetry.

        return k, K, Q_uu_inv

    def _calc_input(self, k, K, pred_xs, sol, alpha, env: Union[VecEnv, gym.Env], env_idx=None):
        """
        Calc input trajectory by using k and K

        Args:
            k (numpy.ndarray): gain, shape(batch, pred_len, input_size)
            K (numpy.ndarray): gain, shape(batch, pred_len, input_size, state_size)
            pred_xs (numpy.ndarray): predicted state,
                shape(batch, pred_len+1, state_size)
            pred_human_pos (numpy.ndarray): predicted state for humans,
                shape (batch, pred_len+1, 2 * #humans)
            sol (numpy.ndarray): input trajectory, previous solutions
                shape(batch, pred_len, input_size)
            alpha (float): param of line search
            env (VecEnv): provide access to `predict_human_traj`
            env_idx (list[int] | None): indices of the environment where the method is called
        :return new_pred_xs (numpy.ndarray): update state trajectory,
                shape(batch, pred_len+1, state_size)
        :return new_pred_human_pos (numpy.ndarray): newly predicted human trajectory
                shape (batch, pred_len+1, 2 * #humans)
        :return new_sol (numpy.ndarray): update input trajectory,
                shape(batch, pred_len, input_size)
        """
        # get size
        batch, pred_len, input_size, state_size = K.shape
        # initialize
        new_pred_xs = np.zeros((batch, pred_len + 1, state_size))
        new_pred_xs[:, 0] = pred_xs[:, 0].copy()  # initial state is same
        pred_human_pos = None
        new_sol = np.zeros((batch, pred_len, input_size))

        for t in range(pred_len):
            new_sol[:, t] = (
                sol[:, t] + alpha * k[:, t] + np.einsum("bij,bj->bi", K[:, t], (new_pred_xs[:, t] - pred_xs[:, t]))
            )
            new_pred_xs[:, t + 1] = self.model.predict_next_state(new_pred_xs[:, t], new_sol[:, t])
        if isinstance(env, VecEnv):
            pred_human_pos = np.array(
                env.env_method("predict_human_traj_constant", self.horizon, self.control_dt, indices=env_idx)
            )
        else:
            pred_human_pos = env.predict_human_traj_constant(self.horizon, self.control_dt)[None, ...]
        return new_pred_xs, pred_human_pos, new_sol

    def _Q(self, f_x, f_u, l_x, l_u, l_xx, l_ux, l_uu, V_x, V_xx, env_idx):
        """
        Computes second order expansion.

        Args:
            f_x (numpy.ndarray): gradient of model with respecto to state,
                shape(batch, state_size, state_size)
            f_u (numpy.ndarray): gradient of model with respecto to input,
                shape(batch, state_size, input_size)
            l_x (numpy.ndarray): gradient of cost with respecto to state,
                shape(batch, state_size, )
            l_u (numpy.ndarray): gradient of cost with respecto to input,
                shape(batch, input_size, )
            l_xx (numpy.ndarray): hessian of cost with respecto to state,
                shape(batch, state_size, state_size)
            l_uu (numpy.ndarray): hessian of cost with respecto to input,
                shape(batch, input_size, input_size)
            l_ux (numpy.ndarray): hessian of cost with respect to state and input,
                shape(batch, input_size, state_size)
            V_x (numpy.ndarray): gradient of Value function,
                shape(batch, state_size, )
            V_xx (numpy.ndarray): hessian of Value function,
                shape(batch, state_size, state_size)
            env_idx (list[int] | None): indices of environments to calculate the Q function
        Returns:
            Q_x (numpy.ndarray): gradient of Q function, shape(batch, state_size, )
            Q_u (numpy.ndarray): gradient of Q function, shape(batch, input_size, )
            Q_xx (numpy.ndarray): hessian of Q fucntion,
                shape(batch, state_size, state_size)
            Q_ux (numpy.ndarray): hessian of Q fucntion,
                shape(batch, input_size, state_size)
            Q_uu (numpy.ndarray): hessian of Q fucntion,
                shape(batch, input_size, input_size)
        """
        # get size
        _, state_size = l_x.shape

        Q_x = l_x + np.einsum("bji,bj->bi", f_x, V_x)
        Q_u = l_u + np.einsum("bji,bj->bi", f_u, V_x)
        Q_xx = l_xx + np.einsum("bji,bjk,bkl->bil", f_x, V_xx, f_x)

        reg = np.einsum("i, ijk->ijk", self.mu[env_idx], np.tile(np.eye(state_size), (len(env_idx), 1, 1)))
        Q_ux = l_ux + np.einsum("bji,bjk,bkl->bil", f_u, (V_xx + reg), f_x)
        Q_uu = l_uu + np.einsum("bji,bjk,bkl->bil", f_u, (V_xx + reg), f_u)

        return Q_x, Q_u, Q_xx, Q_ux, Q_uu

    def __str__(self):
        return "iLQR"

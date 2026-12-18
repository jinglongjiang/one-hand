import optuna
import numpy as np

from crowd_nav.algorithms.ilqr.costs.differential_drive_nav_cost import DifferentialDriveNavCostConfig


class DynamicNavCostConfigFirstOrder(DifferentialDriveNavCostConfig):
    """Optuna-tunable first-order iLQR cost for hyperparameter search."""

    def __init__(self, trial: optuna.Trial, model_config, safety_buffer: float):
        g_xy = trial.suggest_float("goal_xy", 1.0, 30.0)
        g_theta = trial.suggest_float("goal_theta", 1.0, 30.0)
        c_v = trial.suggest_float("control_v", 0.1, 15.0)
        c_w = trial.suggest_float("control_w", 0.1, 15.0)
        human_weight = trial.suggest_float("human_weight", 1.0, 50.0)

        ilqr_weights = {
            "first_order_goal_weights": [g_xy, g_xy, g_theta],
            "second_order_goal_weights": [13.0, 13.0, 21.0, 2.5, 3.9],
            "first_order_control_weights": [c_v, c_w],
            "second_order_control_weights": [5.0, 0.1],
            "human_weight": human_weight,
        }
        super().__init__(model_config=model_config, safety_buffer=safety_buffer, ilqr_weights=ilqr_weights)

import optuna
import numpy as np

from crowd_nav.algorithms.ilqr import NaviLQR
from crowd_sim.models.differential_drive.differential_drive_config import DifferentialDriveConfig
from .dynamic_nav_cost_second_order import DynamicNavCostConfigSecondOrder
from .dynamic_nav_cost_first_order import DynamicNavCostConfigFirstOrder


def objective(
    trial: optuna.Trial,
    env,
    env_config,
    policy_config,
    controller_order: int = 2,
    total_eval_episodes: int = 50,
):
    env.seed(1)
    env.reset()

    model_config = DifferentialDriveConfig(order=controller_order)

    safety_buffer = 1.5 + env_config["Human"]["common"]["radius"] + env_config["Robot"]["common"]["radius"]
    cost_class = DynamicNavCostConfigFirstOrder if controller_order == 1 else DynamicNavCostConfigSecondOrder
    cost_config = cost_class(trial, model_config, safety_buffer)
    ilqr_config = policy_config["iLQR"]

    controller = NaviLQR(
        n_envs=env.num_envs, model_config=model_config, cost_config=cost_config, ilqr_config=ilqr_config
    )

    success_counts = 0
    curr_episode = 0

    while curr_episode < total_eval_episodes:
        g_xs = np.array(env.env_method("get_robot_goal"))
        curr_x = np.array(env.env_method("get_robot_state"))

        actions, cov = controller.predict(
            curr_x=curr_x, g_xs=g_xs, env=env, deterministic=True, return_distribution=True
        )

        obs, rewards, dones, infos = env.step(actions)

        if np.any(dones):
            dones_count = np.count_nonzero(dones)
            curr_episode += dones_count

            for i in np.where(dones)[0]:
                success_counts += infos[i]["reachgoal"]

            controller.reinitialize(dones)

    success_rate = success_counts / total_eval_episodes
    return success_rate

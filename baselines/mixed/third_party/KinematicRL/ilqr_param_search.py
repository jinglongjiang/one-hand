import yaml
import optuna
import logging
from stable_baselines3.common.vec_env import DummyVecEnv
from argparse import ArgumentParser

from crowd_sim import make_env
from crowd_nav.config.robot_ilqr_config import setup_robot_ilqr_config
from crowd_nav.helper.optuna.ilqr_param_search_objective import objective


def parse_args():
    parser = ArgumentParser()
    parser.add_argument("--env_config", type=str, required=True, help="Path to env configuration file")
    parser.add_argument("--policy_config", type=str, required=True, help="Path to policy configuration file")
    parser.add_argument("--robot_ilqr_config", type=str, required=True, help="Path to robot/iLQR YAML file")
    parser.add_argument("--log_file", type=str, required=True, help="Path to the output log file")
    parser.add_argument(
        "--order",
        type=int,
        choices=[1, 2],
        default=2,
        help="iLQR controller order to search (default: 2). Empirically, second-order models perform better.",
    )
    parser.add_argument("--n_trials", type=int, default=100, help="Number of Optuna trials")

    return parser.parse_args()


def load_yaml(yaml_path: str):
    with open(yaml_path, "r", encoding="utf-8") as f:
        data_description = yaml.load(f, yaml.FullLoader)
    return data_description


if __name__ == "__main__":
    args = parse_args()
    env_config = load_yaml(args.env_config)
    policy_config = load_yaml(args.policy_config)

    setup_robot_ilqr_config(args.robot_ilqr_config)

    env = make_env(config=env_config, render_mode="train", render_file=None, seed=1, wrappers=[])()
    env = DummyVecEnv([lambda: env])
    env.seed(1)
    env.reset()

    study_name = f"ilqr_weight_search_order{args.order}"

    optuna_logger = optuna.logging.get_logger("optuna")
    file_handler = logging.FileHandler(args.log_file, mode="a")
    formatter = logging.Formatter("%(asctime)s - %(name)s - %(levelname)s - %(message)s")
    file_handler.setFormatter(formatter)
    optuna_logger.addHandler(file_handler)

    study = optuna.create_study(
        study_name=study_name,
        direction="maximize",
        sampler=optuna.samplers.TPESampler(seed=42),
    )

    optuna_logger.info(f"Starting iLQR weight tuning (order={args.order})...")

    study.optimize(
        lambda trial: objective(
            trial,
            env,
            env_config,
            policy_config,
            controller_order=args.order,
            total_eval_episodes=50,
        ),
        n_trials=args.n_trials,
        n_jobs=1,
    )

    optuna_logger.info("--- Tuning Completed ---")
    optuna_logger.info(f"Best Success Rate: {study.best_value}")
    optuna_logger.info("Best Weights:")
    for key, value in study.best_params.items():
        optuna_logger.info(f"  {key}: {value}")

    if args.order == 2:
        params = study.best_params
        optuna_logger.info("Suggested robot_ilqr config entry (second-order):")
        optuna_logger.info(
            "  second_order_goal_weights: "
            f"[{params['goal_xy']}, {params['goal_xy']}, {params['goal_theta']}, "
            f"{params['goal_v']}, {params['goal_w']}]"
        )
        optuna_logger.info(
            f"  second_order_control_weights: [{params['control_v']}, {params['control_w']}]"
        )
        optuna_logger.info(f"  human_weight: {params['human_weight']}")
    else:
        params = study.best_params
        optuna_logger.info("Suggested robot_ilqr config entry (first-order):")
        optuna_logger.info(
            f"  first_order_goal_weights: [{params['goal_xy']}, {params['goal_xy']}, {params['goal_theta']}]"
        )
        optuna_logger.info(
            f"  first_order_control_weights: [{params['control_v']}, {params['control_w']}]"
        )
        optuna_logger.info(f"  human_weight: {params['human_weight']}")

import os
import yaml
from pathlib import Path
from argparse import ArgumentParser

from crowd_nav.config.robot_ilqr_config import setup_robot_ilqr_config
from crowd_sim import make_env
from crowd_nav.evaluator import Evaluator
from crowd_sim.wrappers import (
    pastObsWrapper_fn,
    validHumanMaskWrapper_fn,
    normalizeActionsWrapper_fn,
    domainRandWrapper_fn,
)
from stable_baselines3 import PPO


def parse_args():
    parser = ArgumentParser()
    parser.add_argument("--log_dir", type=str, default="logs", help="Root path of training logs")
    parser.add_argument("--render", action="store_true", help="Whether to render the evaluation scene.")

    return parser.parse_args()


def load_yaml(yaml_path: Path):
    with open(yaml_path, "r", encoding="utf-8") as f:
        data_description = yaml.load(f, yaml.FullLoader)
    return data_description


def get_wrappers(env_config: dict, train_config: dict, policy_config: dict):
    wrappers = []

    normalize_actions = train_config["rl"]["normalize_actions"]
    human_range = env_config["Sim"]["human_range"]

    randomize_human_num = len(human_range) != 1

    if normalize_actions:
        wrappers.append(normalizeActionsWrapper_fn())
    if randomize_human_num:
        wrappers.append(domainRandWrapper_fn())

    wrappers.append(validHumanMaskWrapper_fn())
    wrappers.append(pastObsWrapper_fn(n_past=policy_config["KinematicRLPolicy"]["n_past"]))

    return wrappers


def main():
    args = parse_args()

    log_dir = Path(args.log_dir)
    results_dir = log_dir / "results"
    models_dir = log_dir / "models"
    backup_dir = log_dir / "backup"
    os.makedirs(results_dir, exist_ok=True)

    env_config = load_yaml(backup_dir / "sim.yaml")
    policy_config = load_yaml(backup_dir / "policy.yaml")
    train_config = load_yaml(backup_dir / "train.yaml")

    robot_ilqr_path = backup_dir / "robot_ilqr.yaml"
    if not robot_ilqr_path.exists():
        raise FileNotFoundError(
            f"Missing {robot_ilqr_path}. Re-run training so the robot/iLQR config is saved in the log backup."
        )
    setup_robot_ilqr_config(str(robot_ilqr_path))

    render = bool(args.render)

    eval_manager = Evaluator(
        eval_env=make_env(
            config=env_config,
            render_mode="video" if render else "train",
            wrappers=get_wrappers(env_config, train_config, policy_config),
        )(),
        model=PPO.load(models_dir / "best_model.zip"),
        out_dir=results_dir,
    )

    eval_manager.evaluate(rule="mixed", render=render)


if __name__ == "__main__":
    main()

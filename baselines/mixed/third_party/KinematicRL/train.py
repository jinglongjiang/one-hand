import os
import yaml
import logging
from shutil import copyfile
from argparse import ArgumentParser

from crowd_nav.config.robot_ilqr_config import setup_robot_ilqr_config
from crowd_nav.trainer import Trainer


def parse_args():
    parser = ArgumentParser()
    parser.add_argument("--logs_dir", type=str, default="logs", help="Path to save training status (logs and models)")
    parser.add_argument("--env_config", type=str, required=True, help="Path to env configuration file")
    parser.add_argument("--train_config", type=str, required=True, help="Path to train configuration file")
    parser.add_argument("--policy_config", type=str, required=True, help="Path to policy configuration file")
    parser.add_argument("--robot_ilqr_config", type=str, required=True, help="Path to robot/iLQR configuration file")

    return parser.parse_args()


def load_yaml(yaml_path: str):
    with open(yaml_path, "r", encoding="utf-8") as f:
        data_description = yaml.load(f, yaml.FullLoader)
    return data_description


def main():
    args = parse_args()

    logs_dir = args.logs_dir
    os.makedirs(logs_dir, exist_ok=True)
    log_file = os.path.join(logs_dir, "kinematicrl.log")
    file_handler = logging.FileHandler(log_file, mode="w")
    logging.basicConfig(level=logging.INFO, handlers=[file_handler])

    backup_dir = os.path.join(logs_dir, "backup")
    os.makedirs(backup_dir, exist_ok=True)
    backup_list = [args.env_config, args.policy_config, args.train_config, args.robot_ilqr_config]
    backup_names = ["sim.yaml", "policy.yaml", "train.yaml", "robot_ilqr.yaml"]

    for i in range(len(backup_list)):
        copyfile(os.path.abspath(backup_list[i]), os.path.join(backup_dir, backup_names[i]))

    save_model_dir = os.path.join(logs_dir, "models")
    os.makedirs(save_model_dir, exist_ok=True)
    save_data_dir = os.path.join(logs_dir, "data")
    os.makedirs(save_data_dir, exist_ok=True)
    save_data_path = os.path.join(save_data_dir, "expert_ilqr.npz")

    env_config = load_yaml(args.env_config)
    policy_config = load_yaml(args.policy_config)
    train_config = load_yaml(args.train_config)

    robot_ilqr_config = setup_robot_ilqr_config(args.robot_ilqr_config)

    controlRL = Trainer(
        env_config=env_config,
        train_config=train_config,
        policy_config=policy_config,
        monitor_dir=os.path.join(logs_dir, "monitor"),
        robot_ilqr_config=robot_ilqr_config,
    )
    controlRL.train(save_data_path=save_data_path, save_model_dir=save_model_dir)


if __name__ == "__main__":
    main()

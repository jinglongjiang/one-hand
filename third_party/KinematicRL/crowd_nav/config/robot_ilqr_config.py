import yaml

from crowd_sim.models.differential_drive.differential_drive_config import DifferentialDriveConfig

_REQUIRED_KEYS = {"control_upper_bound", "control_lower_bound", "ilqr"}


def load_robot_ilqr_config(config_path: str) -> dict:
    with open(config_path, "r", encoding="utf-8") as f:
        config = yaml.safe_load(f)

    missing = _REQUIRED_KEYS - set(config)
    if missing:
        raise KeyError(f"Robot/iLQR config '{config_path}' is missing keys: {sorted(missing)}")

    return config


def setup_robot_ilqr_config(config_path: str) -> dict:
    """Load a robot/iLQR YAML file and apply robot control bounds."""
    config = load_robot_ilqr_config(config_path)
    DifferentialDriveConfig.apply_profile(config)
    return config

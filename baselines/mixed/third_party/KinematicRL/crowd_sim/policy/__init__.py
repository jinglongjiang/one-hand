from .orca import ORCA

policy_factory = {}
policy_factory["orca"] = ORCA

__all__ = ["policy_factory"]

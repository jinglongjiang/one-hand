from types import SimpleNamespace

import pytest
import torch

from p4.prototypes.kinematic_handoff.diagnostic_long import LongCheckpoints


class FakeModel:
    _n_updates = 10

    def __init__(self):
        self.env = SimpleNamespace(num_envs=6)
        self.policy = torch.nn.Linear(1, 1, bias=False)
        self.policy.optimizer = SimpleNamespace(param_groups=[{"lr": 0.0002}])

    def get_env(self):
        return self.env

    def save(self, path):
        pass


def test_parameter_delta_and_safe_episode_limit(tmp_path):
    callback = LongCheckpoints(tmp_path, 3000, 3000, 200)
    callback.model = FakeModel()
    callback.initial = [p.detach().clone() for p in callback.model.policy.parameters()]
    with torch.no_grad():
        callback.model.policy.weight.add_(3)
    callback.record(0)
    assert callback.records[0]["parameter_delta_l2"] == pytest.approx(3)
    callback.completed = 2993
    callback.next_checkpoint = 3000
    callback.locals = {"dones": [True, True, False, False, False, False]}
    assert callback._on_step() is False
    assert callback.completed == 2995

"""P4 direction G --start converge: odd train cases converge on the robot path, even cases are the 99ff993 start."""

import importlib
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from crowd_sim.crowd_sim import CrowdSim
from p4.prototypes.kinematic_handoff.diagnostic import NATIVE
from p4.prototypes.kinematic_handoff.env import ARRIVAL_SCALE, ConvergeStartCrowdSim, make_train_env
from p4.prototypes.kinematic_handoff.run import yaml_file
from p4.prototypes.kinematic_handoff.six_scenes import FrozenSceneCrowdSim

REPO = Path(__file__).resolve().parents[1]
SIM = yaml_file(NATIVE / "configs" / "sim_benchmark.yaml")


@pytest.fixture(scope="module")
def old_env(tmp_path_factory):
    """env.py exactly as committed in 99ff993, imported as a separate package."""
    root = tmp_path_factory.mktemp("old")
    (root / "old99ff993").mkdir()
    (root / "old99ff993" / "__init__.py").write_text("")
    (root / "old99ff993" / "env.py").write_text(subprocess.check_output(
        ["git", "show", "99ff993:p4/prototypes/kinematic_handoff/env.py"], cwd=REPO, text=True))
    sys.path.insert(0, str(root))
    try:
        yield importlib.import_module("old99ff993.env")
    finally:
        sys.path.remove(str(root))


def scenes(venv, resets):
    """Initial observation and every agent's initial state for `resets` consecutive cases of each env."""
    out = []
    for env in venv.envs:
        for _ in range(resets):
            obs, _ = env.reset()
            raw = env.unwrapped
            agents = [raw.robot] + raw.humans
            out.append((raw.case_counter["train"] - 1, obs,
                        np.array([[a.px, a.py, a.gx, a.gy, a.vx, a.vy, a.radius, a.v_pref, a.theta or 0.]
                                  for a in agents]), getattr(raw, "converge_point", None)))
    return out


def test_default_and_circle_start_are_the_native_simulator():
    for venv in (make_train_env(SIM, seed=10), make_train_env(SIM, seed=10, start="circle")):
        assert type(venv.envs[0].unwrapped) is CrowdSim
    assert type(make_train_env(SIM, seed=10, start="converge").envs[0].unwrapped) is ConvergeStartCrowdSim
    with pytest.raises(ValueError):
        make_train_env(SIM, seed=10, start="square")


def test_even_cases_are_bitwise_99ff993_and_odd_cases_converge(old_env):
    old = scenes(old_env.make_train_env(SIM, seed=10000, n_envs=2), 8)
    new = scenes(make_train_env(SIM, seed=10000, n_envs=2, start="converge"), 8)
    circle = scenes(make_train_env(SIM, seed=10000, n_envs=2), 8)
    assert [c for c, *_ in old] == [c for c, *_ in new] == [c for c, *_ in circle]
    for (case, obs_old, state_old, _), (_, obs_new, state_new, point), (_, obs_c, state_c, _) in zip(old, new, circle):
        assert obs_c.tobytes() == obs_old.tobytes() and state_c.tobytes() == state_old.tobytes()
        assert state_new[0].tobytes() == state_old[0].tobytes()  # robot start/goal never change
        if case % 2 == 0:
            assert point is None
            assert obs_new.tobytes() == obs_old.tobytes() and state_new.tobytes() == state_old.tobytes()
            continue
        assert not np.allclose(state_new[1:], state_old[1:])
        px, py, arrival = point
        assert px == 0. and -2 <= py <= 2
        exact = ARRIVAL_SCALE * (10 / 3 + (py + 4 - 5 / 3))  # from rest at a_max = 0.3 to v_max = 1, then cruise
        assert 0.8 * exact <= arrival <= 1.2 * exact
        humans = state_new[1:]
        start, goal = humans[:, :2], humans[:, 2:4]
        radius = np.hypot(start[:, 0] - px, start[:, 1] - py)
        np.testing.assert_allclose(radius, np.clip(humans[:, 7] * arrival, 2, 6))
        np.testing.assert_allclose((start + goal) / 2, np.tile([px, py], (5, 1)), atol=1e-12)
        robot = state_new[0]
        for i in range(5):  # the native minimum separation, against the robot and earlier people
            for other in [robot] + list(humans[:i]):
                limit = humans[i, 6] + other[6] + SIM["Reward"]["discomfort_dist"]
                assert np.hypot(*(start[i] - other[:2])) >= limit and np.hypot(*(start[i] - other[2:4])) >= limit


def test_evaluation_simulators_keep_the_native_generator():
    assert not issubclass(FrozenSceneCrowdSim, ConvergeStartCrowdSim)
    assert FrozenSceneCrowdSim._generate_random_humans is CrowdSim._generate_random_humans
    validation = importlib.import_module("p4.prototypes.kinematic_handoff.validation")
    assert validation.CrowdSim is CrowdSim

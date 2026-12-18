"""Independent native five-person development cases, never frozen test cases."""

from copy import deepcopy
import hashlib
import json
import random

import numpy as np
import torch

from crowd_sim.crowd_sim import CrowdSim
from crowd_sim.wrappers.obswrapper import PastObsStackingWrapper, ValidHumanMaskWrapper


def evaluate_cases(model, sim, case_ids):
    """Return per-case outcomes for one selection (0–99) or held-out (500–999) block.

    The native val counter maps directly to the NumPy scene seed. The frozen
    common-protocol test block starts at seed 1000. Smaller subsets are for smoke.
    """
    ids = list(case_ids)
    if (not ids or any(type(i) is not int for i in ids) or len(set(ids)) != len(ids)
            or not (all(0 <= i < 100 for i in ids) or all(500 <= i < 1000 for i in ids))):
        raise ValueError("Cases must be unique and within one development block: 0–99 or 500–999")
    s, h, r = sim["Sim"], sim["Human"], sim["Robot"]
    if not (s["human_range"] == [4, 5, 6] and s["max_human_num"] == 6 and s["circle_radius"] == 4
            and h["policy"]["name"] == "orca" and r["order"] == 2
            and r["common"]["kinematics"] == "nonholonomic" and r["common"]["visible"] is False
            and r["sensor"]["scan_range"] == 20 and r["sensor"]["fov"] == 360):
        raise ValueError("Expected native five-person circle and invisible second-order robot configuration")

    py_rng, np_rng, torch_rng = random.getstate(), np.random.get_state(), torch.get_rng_state()
    cuda_rng = torch.cuda.get_rng_state_all() if torch.cuda.is_initialized() else None
    policy = model.policy
    training = policy.training
    env = None
    try:
        eval_sim = deepcopy(sim)
        eval_sim["Sim"]["human_range"] = [5]
        env = PastObsStackingWrapper(ValidHumanMaskWrapper(CrowdSim(config=eval_sim, render_mode="train")), n_past=4)
        if env.observation_space.shape != (176,) or env.unwrapped.case_capacity["val"] != 1000:
            raise ValueError("Unexpected native observation or validation partition")
        rows = []
        for case in ids:
            obs, _ = env.reset(options={"phase": "val", "test_case": case, "rule": "circle_crossing"})
            if obs.shape != (176,) or len(env.unwrapped.humans) != 5 or env.unwrapped.robot.visible:
                raise RuntimeError("Native validation reset violated the evaluation contract")
            agents = [env.unwrapped.robot, *env.unwrapped.humans]
            fields = ("px", "py", "vx", "vy", "radius", "gx", "gy", "v_pref", "theta")
            state = [[float(getattr(agent, name)) for name in fields] for agent in agents]
            state_hash = hashlib.sha256(json.dumps(state, separators=(",", ":"), allow_nan=False).encode()).hexdigest()
            reward_sum, steps = 0.0, 0
            while True:
                action, _ = model.predict(obs, deterministic=True)
                action = np.asarray(action)
                if action.shape != (2,) or not np.isfinite(action).all():
                    raise ValueError("Model returned an invalid action")
                obs, reward, terminated, truncated, info = env.step(action)
                if not np.isfinite(reward):
                    raise ValueError("Native environment returned a nonfinite reward")
                reward_sum += float(reward)
                steps += 1
                if terminated or truncated:
                    flags = {"success": info["reachgoal"], "collision": info["collision"], "timeout": info["timeout"]}
                    if (sum(flags.values()) != 1 or bool(flags["timeout"]) != bool(truncated)
                            or bool(terminated) == bool(truncated)):
                        raise RuntimeError("Ambiguous native episode outcome")
                    outcome = next(name for name, flag in flags.items() if flag)
                    rows.append(dict(case_id=case - 500 if case >= 500 else case, native_case_id=case,
                                     scene_seed=case, initial_state_sha256=state_hash,
                                     outcome=outcome, reward=reward_sum, steps=steps))
                    break
        return rows
    finally:
        try:
            if env is not None:
                env.close()
            policy.set_training_mode(training)
        finally:
            random.setstate(py_rng)
            np.random.set_state(np_rng)
            torch.set_rng_state(torch_rng)
            if cuda_rng is not None:
                torch.cuda.set_rng_state_all(cuda_rng)

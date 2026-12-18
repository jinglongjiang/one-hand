"""Reuse the iLQR expert collection across arms that differ only in the policy network.

The collection reads seed, start, machine, configs and simulator/teacher code, never the policy, so its npz is
identical across arms (checked: same demonstration_sha256 for every s101 circle arm per machine). Skipping it is
bit-exact only if the state the collection leaves behind for BC/DAgger is restored too: per-env train case
counters, the iLQR warm start, the episode/teacher counts and the three global RNG states.
"""
import hashlib
import os
import pickle
import random
import shutil
from pathlib import Path

import numpy as np
import torch

from .provenance import sha256

HERE = Path(__file__).resolve().parent
KRL = HERE.parents[2] / "third_party" / "KinematicRL"
CODE = [HERE / "env.py", KRL / "crowd_nav" / "trainer" / "imitation.py"] + sorted(
    p for d in (KRL / "crowd_sim", KRL / "crowd_nav" / "algorithms" / "ilqr") for p in d.rglob("*.py"))


def key(machine, seed, start, expert_episodes, n_envs, config_paths):
    h = hashlib.sha256(repr((machine, seed, start, expert_episodes, n_envs)).encode())
    for p in list(config_paths) + CODE:
        h.update(sha256(p).encode())
    return h.hexdigest()[:16]


def _state(trainer):
    return dict(counters=[dict(e.unwrapped.case_counter) for e in trainer.imitation_env.venv.envs],
                prev_sol=trainer.controller.teacher.prev_sol.copy(),
                counts=(trainer.imitation_env.episodes, trainer.imitation_env.successes,
                        trainer.imitation_env.steps, trainer.controller.calls),
                rng=(random.getstate(), np.random.get_state(), torch.get_rng_state()))


def _restore(trainer, s):
    for e, c in zip(trainer.imitation_env.venv.envs, s["counters"], strict=True):
        e.unwrapped.case_counter.update(c)
    trainer.controller.teacher.prev_sol[...] = s["prev_sol"]
    env = trainer.imitation_env
    env.episodes, env.successes, env.steps, trainer.controller.calls = s["counts"]
    random.setstate(s["rng"][0]); np.random.set_state(s["rng"][1]); torch.set_rng_state(s["rng"][2])


def imitation_learning(trainer, cache_dir, npz_path, il_path, expert_episodes, il_epochs):
    """trainer.imitation_learning with the expert collection served from / saved to cache_dir. Returns 'hit'/'miss'."""
    cache_dir = Path(cache_dir)
    if (cache_dir / "state.pkl").exists():
        shutil.copyfile(cache_dir / "expert_ilqr.npz", npz_path)  # native code skips collection when it exists
        with open(cache_dir / "state.pkl", "rb") as f:
            _restore(trainer, pickle.load(f))
        trainer.imitation_learning(expert_episodes, il_epochs, str(npz_path), str(il_path))
        return "hit"

    from crowd_nav.trainer.imitation import Imitation
    native = Imitation.get_imitation_data

    def collect_and_save(self, *args, **kwargs):
        native(self, *args, **kwargs)
        tmp = Path(f"{cache_dir}.tmp{os.getpid()}")
        tmp.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(npz_path, tmp / "expert_ilqr.npz")
        with open(tmp / "state.pkl", "wb") as f:
            pickle.dump(_state(trainer), f)
        try:
            tmp.rename(cache_dir)  # atomic publish; a concurrent twin that got there first wins
        except OSError:
            shutil.rmtree(tmp, ignore_errors=True)

    Imitation.get_imitation_data = collect_and_save
    try:
        trainer.imitation_learning(expert_episodes, il_epochs, str(npz_path), str(il_path))
    finally:
        Imitation.get_imitation_data = native
    return "miss"

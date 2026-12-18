"""Repeat the IL-to-PPO diagnostic with the native learning-rate budget."""
import argparse
import json
import math
import random
import sys
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import PPO

from .diagnostic import Checkpoints, KinematicRL, NATIVE, ROOT
from .env import make_train_env
from .provenance import finish_run, sha256, start_run
from .run import yaml_file
from .validation import evaluate_cases

INITIAL_SHA256 = "191382e34499aac820c19268723881c140d7e308552429e8986cca70161130c4"
METRICS = ("policy_gradient_loss", "value_loss", "approx_kl", "clip_fraction", "entropy_loss", "explained_variance")


class LoggedPPO(PPO):
    def train(self):
        super().train()
        row = {key: float(self.logger.name_to_value["train/" + key]) for key in METRICS}
        if not all(math.isfinite(value) for value in row.values()):
            raise ValueError("Non-finite PPO metric")
        row.update(timesteps=int(self.num_timesteps), updates=int(self._n_updates),
                   learning_rate=float(self.policy.optimizer.param_groups[0]["lr"]))
        with open(self.metric_path, "a", encoding="utf-8") as stream:
            stream.write(json.dumps(row, allow_nan=False) + "\n")


class LongCheckpoints(Checkpoints):
    def record(self, scheduled):
        super().record(scheduled)
        squared = sum(torch.sum((p.detach().cpu() - initial) ** 2).item()
                      for p, initial in zip(self.model.policy.parameters(), self.initial))
        self.records[-1]["parameter_delta_l2"] = math.sqrt(squared)

    def _on_step(self):
        self.completed += int(np.count_nonzero(self.locals["dones"]))
        if self.completed > self.hard_limit:
            raise RuntimeError("PPO episode hard limit exceeded")
        while self.completed >= self.next_checkpoint:
            self.record(self.next_checkpoint)
            self.next_checkpoint += self.interval
        return self.completed < self.target and self.completed + self.training_env.num_envs <= self.hard_limit


def run(config_path, output, initial):
    config_path, output, initial = Path(config_path).resolve(), Path(output).resolve(), Path(initial).resolve(strict=True)
    cfg = yaml_file(config_path)
    smoke = cfg == {"kind": "w4-long-smoke", "seed": 42, "target": 30, "hard_limit": 36,
                    "interval": 10, "case_end": 502, "n_steps": 16, "batch_size": 8, "n_epochs": 1}
    full = cfg == {"kind": "w4-long", "seed": 42, "target": 3000, "hard_limit": 3000,
                   "interval": 200, "case_end": 1000}
    if not (smoke or full) or sha256(initial) != INITIAL_SHA256:
        raise ValueError("Unfrozen contract or unexpected IL checkpoint")
    paths = [config_path] + [NATIVE / "configs" / name for name in
                             ("sim_benchmark.yaml", "train_benchmark.yaml", "policy.yaml", "robot_ilqr_benchmark.yaml")]
    if torch.cuda.is_available():
        raise RuntimeError("Use CPU only")
    manifest = start_run(output, paths, machine="school", seed=42, device="cpu", command=sys.argv)
    cases = range(500, cfg["case_end"])
    env = None
    try:
        random.seed(42); np.random.seed(42); torch.manual_seed(42)
        sim, train, policy = (yaml_file(path) for path in paths[1:4])
        env = make_train_env(sim, seed=20000, n_envs=6)
        raw = env.envs[0].unwrapped
        policy_config = dict(policy["KinematicRLPolicy"], handle_pad_obs=False,
                             robot_state_dims=raw.robot_state_dims, human_state_dims=raw.human_state_dims,
                             max_human_num=5)
        rl = KinematicRL()
        rl.setup_training(env=env, policy_config=policy_config, n_episodes=train["rl"]["rl_episodes"],
                          device=torch.device("cpu"), learning_rate=train["rl"]["rl_learning_rate"],
                          batch_size=train["rl"]["rl_batch_size"], verbose=1)
        model = rl.model
        if smoke:
            model = PPO(model.policy_class, env, policy_kwargs=model.policy_kwargs, n_steps=cfg["n_steps"],
                        batch_size=cfg["batch_size"], n_epochs=cfg["n_epochs"], ent_coef=0.01,
                        learning_rate=model.learning_rate, device="cpu")
        model.set_parameters(str(initial))
        model.__class__ = LoggedPPO
        model.metric_path = str(output / "ppo-updates.jsonl")
        cb = LongCheckpoints(output, cfg["target"], cfg["hard_limit"], cfg["interval"])
        cb.model = model
        cb.initial = [p.detach().cpu().clone() for p in model.policy.parameters()]
        cb.record(0)
        budget = int(float(train["rl"]["rl_episodes"]) * rl.time_limit / rl.time_step)
        model.learn(total_timesteps=budget, callback=cb, log_interval=1, progress_bar=False)
        if not Path(model.metric_path).is_file():
            raise RuntimeError("No PPO updates")
        if full and cb.completed < 2995:
            raise RuntimeError("Stopped before the final vector-step safety margin")
        if cb.records[-1]["actual_episodes"] != cb.completed:
            cb.record(cb.completed)
        rows = []
        for record in cb.records:
            model.set_parameters(str(output / record["checkpoint"]))
            for row in evaluate_cases(model, sim, cases):
                rows.append(dict(scheduled_episodes=record["scheduled_episodes"],
                                 actual_episodes=record["actual_episodes"], **row))
        result = dict(status="COMPLETED", ppo_episodes=cb.completed, budget_timesteps=budget,
                      initial_sha256=sha256(initial), contract=cfg,
                      updates_sha256=sha256(output / "ppo-updates.jsonl"))
        return finish_run(output, manifest, result, rows, cb.records, cases, 0)
    except BaseException as exc:
        if manifest["status"] == "RUNNING":
            finish_run(output, manifest, {"status": "FAILED", "error": repr(exc)}, [], [], cases, 1)
        raise
    finally:
        if env is not None:
            env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--initial", required=True)
    args = parser.parse_args()
    run(args.config, args.output, args.initial)

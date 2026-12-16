"""Native KinematicRL IL-to-PPO development diagnostic; no method branch."""

import argparse
import hashlib
import json
import random
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback

ROOT = Path(__file__).resolve().parents[3]
NATIVE = ROOT / "third_party" / "KinematicRL"
if str(NATIVE) not in sys.path:
    sys.path.insert(0, str(NATIVE))

from crowd_nav.algorithms.kinematicrl.gated_transformer import KinematicRLPolicy
from crowd_nav.algorithms.kinematicrl import KinematicRL
from crowd_nav.algorithms.ilqr import NaviLQR
from crowd_nav.algorithms.ilqr.costs.differential_drive_nav_cost import DifferentialDriveNavCostConfig
from crowd_sim.models.differential_drive.differential_drive_config import DifferentialDriveConfig
from crowd_nav.config.robot_ilqr_config import setup_robot_ilqr_config
from crowd_nav.trainer import Trainer
from crowd_nav.utils.schedule import schedule

from .validation import evaluate_cases
from .env import make_train_env
from .run import CountTeacher, EpisodeCounts, append_registry, yaml_file
from .provenance import finish_run, sha256, start_run


class Checkpoints(BaseCallback):
    """Save the policy used to collect the crossing step, before PPO updates."""

    def __init__(self, output, target, hard_limit, interval):
        super().__init__()
        self.output = output
        self.target = target
        self.hard_limit = hard_limit
        self.interval = interval
        self.completed = 0
        self.next_checkpoint = interval
        self.records = []

    def record(self, scheduled):
        path = self.output / f"policy-{scheduled:04d}.zip"
        self.model.save(str(path))
        policy_hash = hashlib.sha256()
        for name, tensor in self.model.policy.state_dict().items():
            policy_hash.update(name.encode() + b"\0")
            policy_hash.update(tensor.detach().cpu().contiguous().numpy().tobytes())
        optimizer_lr = self.model.policy.optimizer.param_groups[0]["lr"]
        self.records.append(dict(scheduled_episodes=scheduled, actual_episodes=self.completed,
                                 timesteps=int(self.num_timesteps), updates=int(self.model._n_updates),
                                 checkpoint=path.name, policy_sha256=policy_hash.hexdigest(), optimizer_lr=optimizer_lr))
        print(f"Saved {path.name} at {self.completed} completed PPO episodes", flush=True)

    def _on_step(self):
        self.completed += int(np.count_nonzero(self.locals["dones"]))
        if self.completed > self.hard_limit:
            raise RuntimeError("PPO episode hard limit exceeded")
        while self.completed >= self.next_checkpoint:
            self.record(self.next_checkpoint)
            self.next_checkpoint += self.interval
        # A vector step can finish all environments at once. Stop before it can
        # exceed the hard ceiling, even when the requested target is not met.
        return self.completed < self.target and self.completed + self.training_env.num_envs <= self.hard_limit


class CircleTrainer(Trainer):
    """Use the native IL routine with isolated circle-only data and selection."""

    def __init__(self, sim, train, policy, robot, output, selection_cases, il_cases=10000, ppo_cases=20000,
                 start="circle", rl_class=KinematicRL):
        self.output, self.sim, self.selection_cases = output, sim, selection_cases
        self.selection = []
        self.best_reward = float("-inf")
        self.best_origin = None
        self.gamma = train["gamma"]
        self.normalize_actions = train["rl"]["normalize_actions"]
        self.bc_learning_rate = train["il"]["bc_learning_rate"]
        self.dagger_learning_rate = train["il"]["dagger_learning_rate"]
        self.il_batch_size = train["il"]["il_batch_size"]
        self.use_kl = train["il"]["use_kl"]
        n_past = policy["KinematicRLPolicy"]["n_past"]
        self.train_env = make_train_env(sim, seed=ppo_cases, n_envs=train["n_envs"], start=start, n_past=n_past)
        self.imitation_env = EpisodeCounts(make_train_env(sim, seed=il_cases, n_envs=train["n_envs"], start=start, n_past=n_past))
        self.started = time.monotonic()
        model_config = DifferentialDriveConfig(order=sim["Robot"]["order"])
        cost = DifferentialDriveNavCostConfig(
            model_config=model_config,
            safety_buffer=1.5 + sim["Human"]["common"]["radius"] + sim["Robot"]["common"]["radius"],
            ilqr_weights=robot["ilqr"])
        self.controller = CountTeacher(NaviLQR(n_envs=train["n_envs"], model_config=model_config,
                                               cost_config=cost, ilqr_config=policy["iLQR"]))
        raw = self.train_env.envs[0].unwrapped
        policy_config = dict(policy["KinematicRLPolicy"], handle_pad_obs=False,
                             robot_state_dims=raw.robot_state_dims, human_state_dims=raw.human_state_dims,
                             max_human_num=5)
        self.rl = rl_class()
        self.rl.setup_training(env=self.train_env, policy_config=policy_config,
                               n_episodes=train["rl"]["rl_episodes"], device=torch.device("cpu"),
                               learning_rate=train["rl"]["rl_learning_rate"],
                               batch_size=train["rl"]["rl_batch_size"], verbose=1)

    def _evaluate(self, phase):
        if phase != "val":
            raise ValueError("Only development selection is allowed")
        before_eval = time.monotonic()
        cases = evaluate_cases(self.rl.model, self.sim, self.selection_cases)
        mean = float(np.mean([row["reward"] for row in cases]))
        index = len(self.selection) + 1
        stage = "BC" if index <= 5 else "DAgger"
        if index in (5, 9):
            self.rl.save(str(self.output / ("last-bc" if index == 5 else "last-dagger")))
        if mean > self.best_reward:
            self.best_reward, self.best_origin = mean, f"{stage}-{index if index <= 5 else index - 5}"
        self.selection.append(dict(block=index, stage=stage, mean_reward=mean, cases=cases,
                                   elapsed_seconds=time.monotonic() - self.started,
                                   selection_seconds=time.monotonic() - before_eval,
                                   il_env_steps=self.imitation_env.steps, il_episodes=self.imitation_env.episodes,
                                   il_successes=self.imitation_env.successes,
                                   teacher_actions=self.controller.calls * self.imitation_env.num_envs))
        print(f"{stage} block {index}, {self.imitation_env.episodes} IL episodes, "
              f"{self.imitation_env.steps} IL steps, mean selection reward {mean:.5f}", flush=True)
        return mean, float(np.std([row["reward"] for row in cases]))


def validate_contract(cfg):
    full = dict(kind="w4-mother-diagnostic", seed=42, expert_episodes=3000, il_epochs=50,
                n_envs=6, ppo_target_episodes=600, ppo_hard_limit=3000,
                checkpoint_interval=100, diagnostic_cases=[500, 1000])
    smoke = dict(kind="w4-mother-diagnostic-smoke", seed=42, expert_episodes=6, il_epochs=10,
                 n_envs=6, ppo_target_episodes=12, ppo_hard_limit=24,
                 checkpoint_interval=6, diagnostic_cases=[500, 502], smoke_n_steps=16,
                 smoke_batch_size=8, smoke_n_epochs=1)
    if cfg not in (full, smoke):
        raise ValueError("Configuration does not match a frozen W4 diagnostic contract")


def run(config_path, output):
    config_path = Path(config_path).resolve()
    cfg = yaml_file(config_path)
    validate_contract(cfg)
    output = Path(output).resolve()
    if output == ROOT or ROOT in output.parents:
        raise ValueError("Output must be outside the source tree")
    paths = [config_path] + [NATIVE / "configs" / name for name in
                             ("sim_benchmark.yaml", "train_benchmark.yaml", "policy.yaml", "robot_ilqr_benchmark.yaml")]
    if torch.cuda.is_available():
        raise RuntimeError("Use the allocated CPU-only environment")
    manifest = start_run(output, paths, machine="school", seed=cfg["seed"], device="cpu", command=sys.argv)
    expected_cases = range(*cfg["diagnostic_cases"])
    trainer = None
    try:
        sim, train, policy = (yaml_file(path) for path in paths[1:4])
        if sim["Sim"]["val_size"] != 100 or sim["Robot"]["common"]["visible"]:
            raise ValueError("Unexpected native selection pool or robot visibility")
        train["n_envs"] = cfg["n_envs"]
        train["il"]["il_episodes"] = cfg["expert_episodes"]
        train["il"]["il_epochs"] = cfg["il_epochs"]
        train["rl"]["rl_episodes"] = cfg["ppo_target_episodes"]
        seed = cfg["seed"]
        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        robot = setup_robot_ilqr_config(str(paths[4]))
        trainer = CircleTrainer(sim, train, policy, robot, output,
                                range(2 if cfg["kind"].endswith("smoke") else 100))
        if "smoke_n_steps" in cfg:
            # Smoke uses the same native IL and callback path with a shorter PPO rollout.
            old = trainer.rl.model
            trainer.rl.model = PPO(KinematicRLPolicy, trainer.train_env, policy_kwargs=old.policy_kwargs,
                                   n_steps=cfg["smoke_n_steps"], batch_size=cfg["smoke_batch_size"],
                                   n_epochs=cfg["smoke_n_epochs"], ent_coef=0.01,
                                   learning_rate=schedule(warmup_ratio=0.0, max_lr=train["rl"]["rl_learning_rate"],
                                                          min_lr=1e-6), device=old.device)
        il_path = output / "imitation_PPO"
        trainer.imitation_learning(cfg["expert_episodes"], cfg["il_epochs"],
                                   str(output / "expert_ilqr.npz"), str(il_path))
        trainer.rl.load(str(il_path))
        model = trainer.rl.model
        checkpoints = Checkpoints(output, cfg["ppo_target_episodes"], cfg["ppo_hard_limit"],
                                  cfg["checkpoint_interval"])
        checkpoints.model = model
        checkpoints.record(0)
        il_seconds = time.monotonic() - trainer.started
        ppo_start = time.monotonic()
        total_timesteps = int(cfg["ppo_target_episodes"] * trainer.rl.time_limit / trainer.rl.time_step)
        # The native observer evaluates mixed scenes and does not change PPO updates.
        model.learn(total_timesteps=total_timesteps, callback=checkpoints,
                    log_interval=trainer.rl.log_interval, progress_bar=False)
        if len(trainer.selection) != 9:
            raise RuntimeError("Expected all five BC and four DAgger selection points")
        expected = list(range(0, cfg["ppo_target_episodes"] + 1, cfg["checkpoint_interval"]))
        if [item["scheduled_episodes"] for item in checkpoints.records] != expected:
            raise RuntimeError("Not all scheduled PPO checkpoints were reached")
        if cfg["kind"].endswith("smoke") and model._n_updates < 1:
            raise RuntimeError("Smoke completed without a PPO update")
        ppo_seconds = time.monotonic() - ppo_start
        rows = []
        stage_records = [dict(scheduled_episodes=-2, actual_episodes=0, checkpoint="last-bc.zip"),
                         dict(scheduled_episodes=-1, actual_episodes=0, checkpoint="last-dagger.zip")]
        for record in stage_records + checkpoints.records:
            model.set_parameters(str(output / record["checkpoint"]))
            eval_start = time.monotonic()
            cases = evaluate_cases(model, sim, expected_cases)
            record["evaluation_seconds"] = time.monotonic() - eval_start
            for row in cases:
                rows.append(dict(scheduled_episodes=record["scheduled_episodes"],
                                 actual_episodes=record["actual_episodes"], **row))
        result = dict(status="COMPLETED", ppo_episodes=checkpoints.completed, best_il_origin=trainer.best_origin,
                      selection=trainer.selection, il_seconds=il_seconds, ppo_seconds=ppo_seconds,
                      ppo_updates=model._n_updates, ppo_timesteps=int(model.num_timesteps),
                      cases_per_checkpoint=len(expected_cases), contract=cfg,
                      il_model_sha256=sha256(output / "imitation_PPO.zip"),
                      demonstration_sha256=sha256(output / "expert_ilqr.npz"))
        return finish_run(output, manifest, result, rows, stage_records + checkpoints.records, expected_cases, 0)
    except BaseException:
        if manifest["status"] == "RUNNING":
            finish_run(output, manifest, {"status": "FAILED", "error": traceback.format_exc()},
                       [], [], expected_cases, 1)
        raise
    finally:
        if trainer is not None:
            trainer.train_env.close()
            trainer.imitation_env.close()
        append_registry(manifest, output)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()
    result = run(args.config, args.output)
    print(json.dumps({k: result[k] for k in ("status", "ppo_episodes", "ppo_updates", "best_il_origin")}, indent=2))


if __name__ == "__main__":
    main()

"""Bounded candidate-only native KinematicRL handoff smoke; no evaluation."""

import argparse
import csv
import fcntl
import hashlib
import json
import os
import subprocess
import sys
import time
import traceback
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
import yaml
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.vec_env import VecEnvWrapper

from crowd_nav.algorithms.ilqr import NaviLQR
from crowd_nav.algorithms.ilqr.costs.differential_drive_nav_cost import DifferentialDriveNavCostConfig
from crowd_nav.algorithms.kinematicrl import KinematicRL
from crowd_nav.algorithms.kinematicrl.gated_transformer import KinematicRLPolicy
from crowd_nav.config.robot_ilqr_config import setup_robot_ilqr_config
from crowd_nav.trainer.imitation import Imitation
from crowd_nav.utils.dataset import ControlDataset
from crowd_nav.utils.schedule import schedule
from crowd_sim.models.differential_drive.differential_drive_config import DifferentialDriveConfig

from .collect import PairedTrainingEnv
from .env import make_train_env
from .ppo import HandoffPPO


ROOT = Path(__file__).resolve().parents[3]
NATIVE = ROOT / "third_party" / "KinematicRL"
CONTRACT = dict(kind="w4-handoff-candidate-smoke", model_seed=42, il_case=10000, ppo_case=20000,
                expert_episodes=2, bc_epochs=1, dagger_episodes=1, ppo_steps=16, batch_size=8, ppo_epochs=1)


def yaml_file(path):
    with path.open(encoding="utf-8") as stream:
        return yaml.load(stream, Loader=yaml.FullLoader)


def require_clean():
    status = subprocess.check_output(["git", "status", "--porcelain", "--untracked-files=all"], cwd=ROOT, text=True)
    if status:
        raise RuntimeError("Smoke requires a clean, committed source tree")
    return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def append_registry(manifest, output):
    path = ROOT / "results" / "registry.csv"
    path.parent.mkdir(exist_ok=True)
    fields = ["run_id", "git_hash", "config", "seed", "machine", "status", "SR", "CR", "TR", "artifacts"]
    row = dict(run_id=output.name, git_hash=manifest["git_hash"], config=manifest["config_path"],
               seed=manifest["seed"], machine=manifest["machine"], status=manifest["status"], artifacts=str(output))
    with path.open("a+", newline="", encoding="utf-8") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        stream.seek(0, 2)
        writer = csv.DictWriter(stream, fieldnames=fields)
        if stream.tell() == 0:
            writer.writeheader()
        writer.writerow(row)
        stream.flush()
        os.fsync(stream.fileno())


def now():
    return datetime.now(timezone.utc).isoformat()


class CountTeacher:
    def __init__(self, teacher):
        self.teacher = teacher
        self.calls = 0

    def __getattr__(self, name):
        return getattr(self.teacher, name)

    def predict(self, *args, **kwargs):
        self.calls += 1
        return self.teacher.predict(*args, **kwargs)


class EpisodeCounts(VecEnvWrapper):
    def __init__(self, venv):
        super().__init__(venv)
        self.episodes = 0
        self.successes = 0
        self.steps = 0

    def reset(self):
        return self.venv.reset()

    def step_wait(self):
        obs, rewards, dones, infos = self.venv.step_wait()
        self.steps += self.num_envs
        self.episodes += int(np.count_nonzero(dones))
        self.successes += sum(int(info.get("reachgoal", 0)) for done, info in zip(dones, infos) if done)
        return obs, rewards, dones, infos


class PPOCounts(BaseCallback):
    def __init__(self):
        super().__init__()
        self.episodes = 0
        self.successes = 0

    def _on_step(self):
        for done, info in zip(self.locals["dones"], self.locals["infos"]):
            if done:
                self.episodes += 1
                self.successes += int(info.get("reachgoal", 0))
        return True


def controller(sim_config, policy_config, robot_config):
    model = DifferentialDriveConfig(order=2)
    cost = DifferentialDriveNavCostConfig(
        model_config=model,
        safety_buffer=1.5 + sim_config["Human"]["common"]["radius"] + sim_config["Robot"]["common"]["radius"],
        ilqr_weights=robot_config["ilqr"],
    )
    return NaviLQR(n_envs=1, model_config=model, cost_config=cost, ilqr_config=policy_config["iLQR"])


def run(output):
    revision = require_clean()
    config = yaml_file(ROOT / "configs" / "w4-handoff-smoke.yaml")
    if config != CONTRACT:
        raise ValueError("Only the fixed candidate smoke contract is supported")
    output = Path(output).resolve()
    if output == ROOT or ROOT in output.parents:
        raise ValueError("Output must be outside the source tree")
    config_paths = [ROOT / "configs" / "w4-handoff-smoke.yaml"] + [
        NATIVE / "configs" / name for name in
        ("sim_benchmark.yaml", "policy.yaml", "robot_ilqr_benchmark.yaml", "train_benchmark.yaml")]
    configs = {str(path.relative_to(ROOT)): {"contents": path.read_text(encoding="utf-8"), "sha256": sha256(path)}
               for path in config_paths}
    output.mkdir(parents=True, exist_ok=False)
    manifest = dict(git_hash=revision, config_path=str(config_paths[0]), config=config, configurations=configs,
                    seed=config["model_seed"], machine="school", device="cpu", command=sys.argv,
                    start_time=now(), end_time=None, exit_code=None, mode="candidate-smoke", status="RUNNING",
                    pid=os.getpid(), python=sys.version)
    (output / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    result = {"status": "started", "revision": revision, "contract": config, "phases": {}}
    start = time.monotonic()
    il_env = ppo_env = teacher = model = None
    try:
        sim = yaml_file(NATIVE / "configs" / "sim_benchmark.yaml")
        policy = yaml_file(NATIVE / "configs" / "policy.yaml")
        robot = setup_robot_ilqr_config(str(NATIVE / "configs" / "robot_ilqr_benchmark.yaml"))
        torch.manual_seed(config["model_seed"])
        np.random.seed(config["model_seed"])
        il_env = EpisodeCounts(make_train_env(sim, seed=config["il_case"]))
        teacher = CountTeacher(controller(sim, policy, robot))
        supervised = Imitation(gamma=0.99, env=il_env, controller=teacher)

        # PPO's own seed would overwrite the training-case counter on reset.
        ppo_env = PairedTrainingEnv(make_train_env(sim, seed=config["ppo_case"]), controller(sim, policy, robot))
        raw = ppo_env.venv.envs[0].unwrapped
        policy_config = dict(policy["KinematicRLPolicy"], handle_pad_obs=False,
                             robot_state_dims=raw.robot_state_dims, human_state_dims=raw.human_state_dims,
                             max_human_num=5)
        model = HandoffPPO(KinematicRLPolicy, ppo_env, policy_kwargs={"policy_config": policy_config},
                           n_steps=config["ppo_steps"], batch_size=config["batch_size"], n_epochs=config["ppo_epochs"],
                           learning_rate=schedule(warmup_ratio=0.0, max_lr=0.0002, min_lr=1e-6),
                           ent_coef=0.01, seed=None, device="cpu")
        student = KinematicRL()
        student.model, student.device = model, torch.device("cpu")

        tick = time.monotonic()
        data_path = output / "expert_ilqr.npz"
        il_raw = il_env.venv.envs[0].unwrapped
        if il_raw.case_counter["train"] != config["il_case"] or any(seed is not None for seed in il_env.venv._seeds):
            raise RuntimeError("Unexpected IL case counter or pending reset seed")
        supervised.get_imitation_data(n_episodes=config["expert_episodes"], save_path=str(data_path),
                                      normalize_actions=False, use_kl=True)
        data = np.load(data_path)
        dataset = ControlDataset(data["expert_observations"], data["expert_actions"],
                                 data["expert_action_stds"], data["expert_values"])
        result["phases"]["expert"] = dict(episodes=il_env.episodes, successes=il_env.successes,
                                          steps=il_env.steps, teacher_calls=teacher.calls,
                                          samples=len(dataset), first_case=config["il_case"],
                                          next_case=il_raw.case_counter["train"], seconds=time.monotonic() - tick)
        if len(dataset) < 2:
            result["status"] = "no_usable_successful_expert_trajectory"
            return result

        tick = time.monotonic()
        supervised.learn_from_control(student=student, dataset=dataset, learning_rate=0.001,
                                      batch_size=config["batch_size"], epochs=config["bc_epochs"], use_kl=True)
        result["phases"]["bc"] = dict(epochs=config["bc_epochs"], seconds=time.monotonic() - tick)
        tick, before, successful, steps, calls = (time.monotonic(), il_env.episodes, il_env.successes,
                                                   il_env.steps, teacher.calls)
        teacher.reinitialize()
        aggregate = supervised.DAgger(rl=student, dagger_episodes=config["dagger_episodes"], normalize_actions=False,
                                       use_kl=True, batch_size=config["batch_size"], dagger_lr=0.0001,
                                       init_dataset=dataset)
        result["phases"]["dagger"] = dict(episodes=il_env.episodes - before, successes=il_env.successes - successful,
                                          aggregate_samples=len(aggregate), new_samples=len(aggregate) - len(dataset),
                                          steps=il_env.steps - steps, teacher_calls=teacher.calls - calls,
                                          next_case=il_raw.case_counter["train"], epochs=1,
                                          seconds=time.monotonic() - tick)
        model.save(str(output / "candidate_il"))
        model = HandoffPPO.load(str(output / "candidate_il.zip"), env=ppo_env, device="cpu")
        # Explicitly verify SB3 did not schedule a reset seed that would override this range.
        if any(seed is not None for seed in ppo_env.venv._seeds):
            raise RuntimeError("Unexpected SB3 environment seed; refusing to overlap case streams")
        before_case = raw.case_counter["train"]
        if before_case != config["ppo_case"]:
            raise RuntimeError("PPO case counter changed before learning")
        counts = PPOCounts()
        tick = time.monotonic()
        model.learn(total_timesteps=config["ppo_steps"], callback=counts)
        result["phases"]["ppo"] = dict(timesteps=model.num_timesteps, episodes=counts.episodes,
                                       successes=counts.successes, seconds=time.monotonic() - tick,
                                       first_case=before_case, next_case=raw.case_counter["train"],
                                       learning_rate=model.policy.optimizer.param_groups[0]["lr"],
                                       learning_rate_note="one rollout uses schedule endpoint, not early-training rate",
                                       handoff=model.last_handoff)
        model.save(str(output / "candidate_ppo"))
        obs = np.zeros(ppo_env.observation_space.shape, dtype=np.float32)
        action, _ = model.policy.predict(obs, deterministic=True)
        if action.shape != (2,) or not np.isfinite(action).all():
            raise RuntimeError("Standalone policy inference failed")
        result["standalone_policy_inference"] = "finite action; no teacher or environment step"
        result["status"] = "completed"
        return result
    except BaseException as exc:
        result["status"] = "failed"
        result["error"] = f"{type(exc).__name__}: {exc}"
        manifest["error"] = traceback.format_exc()
        raise
    finally:
        result["seconds"] = time.monotonic() - start
        result["actual_counts"] = dict(
            il_steps=il_env.steps if il_env is not None else 0,
            il_episodes=il_env.episodes if il_env is not None else 0,
            il_teacher_calls=teacher.calls if teacher is not None else 0,
            ppo_live_steps=ppo_env.live_steps if ppo_env is not None else 0,
            ppo_teacher_calls=ppo_env.teacher_calls if ppo_env is not None else 0,
            ppo_branch_steps=ppo_env.branch_steps if ppo_env is not None else 0,
        )
        result["artifact_sha256"] = {p.name: sha256(p) for p in
                                     (output / "expert_ilqr.npz", output / "candidate_il.zip", output / "candidate_ppo.zip")
                                     if p.is_file()}
        (output / "result.json").write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
        manifest.update(end_time=now(), exit_code=0 if result["status"] == "completed" else 1,
                        status="COMPLETED" if result["status"] == "completed" else "FAILED", result=result)
        (output / "manifest.json").write_text(json.dumps(manifest, indent=2, allow_nan=False), encoding="utf-8")
        append_registry(manifest, output)
        if il_env is not None:
            il_env.close()
        if ppo_env is not None:
            ppo_env.close()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", required=True, help="new candidate smoke output directory")
    args = parser.parse_args()
    result = run(args.output)
    print(json.dumps(result, indent=2, allow_nan=False))
    if result["status"] != "completed":
        raise SystemExit(1)


if __name__ == "__main__":
    main()

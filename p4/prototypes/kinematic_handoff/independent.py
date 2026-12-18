"""P0-B: one fully independent KinematicRL seed, W4 r5 IL recipe followed by the W4 r7 PPO recipe.

Unlike the W4 s47/s48 arms, the seed changes the network/optimizer RNG and also the
training case streams, so the iLQR demonstrations, DAgger and PPO episodes differ.
"""

import argparse
import json
import pickle
import random
import shutil
import sys
import time
import traceback
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import PPO

from .diagnostic import CircleTrainer, KinematicRL, NATIVE, ROOT
from .diagnostic_long import LoggedPPO, LongCheckpoints
from .env import make_train_env
from . import expert_cache
from .pooling import ARMS, POLICIES, arm_name, arm_of, use_pooling
from .provenance import finish_run, sha256, start_run
from .run import append_registry, yaml_file
from .validation import evaluate_cases

from crowd_nav.config.robot_ilqr_config import setup_robot_ilqr_config

FULL = dict(kind="p0-b-independent", expert_episodes=3000, il_epochs=50, il_rl_episodes=600,
            selection_cases=100, target=3000, hard_limit=3000, interval=200, case_end=1000)
SMOKE = dict(kind="p0-b-independent-smoke", expert_episodes=6, il_epochs=10, il_rl_episodes=12,
             selection_cases=2, target=30, hard_limit=36, interval=10, case_end=502,
             n_steps=16, batch_size=8, n_epochs=1)
# s42 (r5/r7) used case bases 10000 (IL) and 20000 (PPO), i.e. seed 0 here. Six ranks span
# 5e5 cases, so bases 1e6 apart never overlap; all are train cases (NumPy seed >= 2000).
CASE_STRIDE = 1_000_000
SEEDS = range(100, 200)
EXPERT_HASHES = {
    101: ("b2bef92a1d225d78bf1cacd8ddf132f204f2082b3fa5c950867030b1aa8e9a6d", "38594424294e69583726165dc6041290c1c668f7ada30a968ea0b6c30a9af4f5"),
    102: ("5928c6bf0762e3097c084b9f7d09ad7450a2e7cedf974d0aecf272a382a50174", "52d7fe62f5ae922db4ff1ea9e2fcd65210405cbe9eaf33b9e605c7a0325fac98"),
    103: ("ec6399f818302ccaab6cd9d88fb77256ca1d346d1b550aa83336f4b067b18732", "81bf1ab0c50ba234c542fe72bc82a1a7e2114df66aa1e57df7e5bbb1ce153f5a"),
}


def case_bases(seed):
    return 10000 + seed * CASE_STRIDE, 20000 + seed * CASE_STRIDE


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def run(config_path, output, seed, machine, pooling="mean", order="st", repr="world", start="circle", future="none", hist_mult=1, expert_cache=None, expert_state=None, architecture=None):
    config_path, output = Path(config_path).resolve(), Path(output).resolve()
    cfg = yaml_file(config_path)
    if cfg not in (FULL, SMOKE) or seed not in SEEDS:
        raise ValueError("Unfrozen P0-B contract or seed outside 100..199")
    smoke = cfg == SMOKE
    if future == "learn" and not expert_cache:
        raise ValueError("Learned future tokens require the matching labelled expert cache")
    if bool(expert_cache) != bool(expert_state):
        raise ValueError("Expert cache reuse requires its matching post-collection state")
    if expert_cache and (start != "converge" or seed not in EXPERT_HASHES or
                         (sha256(expert_cache), sha256(expert_state)) != EXPERT_HASHES[seed]):
        raise ValueError("Expert cache, state, seed or start do not match the original collection")
    paths = [config_path] + [NATIVE / "configs" / name for name in
                             ("sim_benchmark.yaml", "train_benchmark.yaml", "policy.yaml", "robot_ilqr_benchmark.yaml")]
    if torch.cuda.is_available():
        raise RuntimeError("Use CPU only")
    arm = arm_name(pooling, order, repr)
    if hist_mult not in (1, 2) or (hist_mult == 2 and future != "none"):
        raise ValueError("Choose future tokens or double history, not both")
    if (future != "none" or hist_mult != 1) and arm != "tsmax":
        raise ValueError("Future and long-history arms require tsmax")
    if architecture and (hist_mult != 1 or start != "converge"):
        raise ValueError("H8 requires four frames and converge starts")
    use_pooling(pooling, order, repr, future=future, architecture=architecture)
    print(f"pooling: {pooling} order: {order} repr: {repr} start: {start} future: {future} hist_mult: {hist_mult}", flush=True)
    manifest = start_run(output, paths, machine=machine, seed=seed, device="cpu", command=sys.argv)
    il_cases, ppo_cases = case_bases(seed)
    dev_cases = range(500, cfg["case_end"])
    trainer = env = None
    try:
        sim, train, policy = (yaml_file(path) for path in paths[1:4])
        policy["KinematicRLPolicy"]["n_past"] *= hist_mult
        if expert_cache:
            cache = output / "expert_ilqr.npz"
            if hist_mult == 1:
                shutil.copyfile(expert_cache, cache)
            else:
                from .future_data import expert_sequences
                with np.load(expert_cache) as data:
                    entries = {key: data[key] for key in data.files}
                entries["expert_observations"] = expert_sequences(entries["expert_observations"])[0]
                np.savez_compressed(cache, **entries)
        if sim["Sim"]["val_size"] != 100 or sim["Robot"]["common"]["visible"]:
            raise ValueError("Unexpected native selection pool or robot visibility")
        rl_episodes = train["rl"]["rl_episodes"]
        # IL stage: identical to diagnostic.run (r5) up to imitation_learning.
        train["n_envs"] = 6
        train["il"]["il_episodes"] = cfg["expert_episodes"]
        train["il"]["il_epochs"] = cfg["il_epochs"]
        train["rl"]["rl_episodes"] = cfg["il_rl_episodes"]
        seed_all(seed)
        robot = setup_robot_ilqr_config(str(paths[4]))
        if future == "learn":
            from .future_training import FutureKinematicRL
            rl_class = FutureKinematicRL
        else:
            rl_class = KinematicRL
        trainer = CircleTrainer(sim, train, policy, robot, output, range(cfg["selection_cases"]),
                                il_cases=il_cases, ppo_cases=ppo_cases, start=start, rl_class=rl_class)
        if expert_state:
            with open(expert_state, "rb") as stream:
                state = pickle.load(stream)
            for env_item, counters in zip(trainer.imitation_env.venv.envs, state["counters"], strict=True):
                env_item.unwrapped.case_counter.update(counters)
            trainer.controller.teacher.prev_sol[...] = state["prev_sol"]
            counts = state["counts"]
            trainer.imitation_env.episodes, trainer.imitation_env.successes, trainer.imitation_env.steps, trainer.controller.calls = counts
            random.setstate(state["rng"][0]); np.random.set_state(state["rng"][1]); torch.set_rng_state(state["rng"][2])
            print(f"restored expert state: {counts[0]} episodes, counters: {[c['train'] for c in state['counters']]}", flush=True)
        encoder = trainer.rl.model.policy.features_extractor
        print(f"encoder: {type(encoder).__module__}.{type(encoder).__name__} n_past: {encoder.n_past}", flush=True)
        if architecture:
            param = getattr(encoder, architecture)
            assert torch.count_nonzero(param) == 0
            print("zero initial parameter", architecture, param.numel(), flush=True)
        if future == "learn":
            with np.load(output / "expert_ilqr.npz") as data:
                trainer.rl.set_expert_labels(data["expert_observations"])
            print(f"future expert labels ready: {len(trainer.rl.future_index)} observations, auxiliary weight 0.1", flush=True)
        il_path = output / "imitation_PPO"
        cache = expert_cache.key(machine, seed, start, cfg["expert_episodes"], train["n_envs"], paths[1:])
        expert_status = expert_cache.imitation_learning(
            trainer, output.parent.parent / "expert-cache" / cache, output / "expert_ilqr.npz", il_path,
            cfg["expert_episodes"], cfg["il_epochs"])
        print(f"expert cache {cache}: {expert_status}", flush=True)
        if len(trainer.selection) != 9:
            raise RuntimeError("Expected all five BC and four DAgger selection points")
        il_seconds = time.monotonic() - trainer.started
        print(f"IL done: best {trainer.best_origin} in {il_seconds:.0f}s", flush=True)

        # PPO stage: identical to diagnostic_long.run (r7) with this seed and case base.
        ppo_start = time.monotonic()
        seed_all(seed)
        env = make_train_env(sim, seed=ppo_cases, n_envs=6, start=start, n_past=policy["KinematicRLPolicy"]["n_past"])
        if pooling == "pss":
            from .opponents import add_pss_shaping
            env = add_pss_shaping(env, int(float(rl_episodes) * trainer.rl.time_limit / trainer.rl.time_step))
        raw = env.envs[0].unwrapped
        policy_config = dict(policy["KinematicRLPolicy"], handle_pad_obs=False,
                             robot_state_dims=raw.robot_state_dims, human_state_dims=raw.human_state_dims,
                             max_human_num=5)
        rl = KinematicRL()
        rl.setup_training(env=env, policy_config=policy_config, n_episodes=rl_episodes,
                          device=torch.device("cpu"), learning_rate=train["rl"]["rl_learning_rate"],
                          batch_size=train["rl"]["rl_batch_size"], verbose=1)
        model = rl.model
        if smoke:
            model = PPO(model.policy_class, env, policy_kwargs=model.policy_kwargs, n_steps=cfg["n_steps"],
                        batch_size=cfg["batch_size"], n_epochs=cfg["n_epochs"], ent_coef=0.01,
                        learning_rate=model.learning_rate, device="cpu")
        model.set_parameters(str(il_path) + ".zip")
        if {arm_of(trainer.rl.model.policy.features_extractor), arm_of(model.policy.features_extractor)} != {arm}:
            raise RuntimeError("Pooling/order/repr of the built policies differs from --pooling/--order/--repr")
        if future == "learn":
            from .future_training import FutureLoggedPPO
            model.__class__ = FutureLoggedPPO
        else:
            model.__class__ = LoggedPPO
        model.metric_path = str(output / "ppo-updates.jsonl")
        cb = LongCheckpoints(output, cfg["target"], cfg["hard_limit"], cfg["interval"])
        cb.model = model
        cb.initial = [p.detach().cpu().clone() for p in model.policy.parameters()]
        cb.record(0)
        budget = int(float(rl_episodes) * rl.time_limit / rl.time_step)
        model.learn(total_timesteps=budget, callback=cb, log_interval=1, progress_bar=False)
        if not Path(model.metric_path).is_file():
            raise RuntimeError("No PPO updates")
        if not smoke and cb.completed < 2995:
            raise RuntimeError("Stopped before the final vector-step safety margin")
        if cb.records[-1]["actual_episodes"] != cb.completed:
            cb.record(cb.completed)
        ppo_seconds = time.monotonic() - ppo_start
        if architecture:
            learned = getattr(model.policy.features_extractor, architecture).detach()
            if not torch.isfinite(learned).all() or not torch.count_nonzero(learned):
                raise RuntimeError("Invalid or unchanged architecture parameter")
            print("learned parameter", architecture, learned.numel(), learned.norm().item(), flush=True)

        # Development curve on val 500..999, as r5 (last BC/DAgger) plus r7 (PPO points).
        stage_records = [dict(scheduled_episodes=-2, actual_episodes=0, checkpoint="last-bc.zip"),
                         dict(scheduled_episodes=-1, actual_episodes=0, checkpoint="last-dagger.zip")]
        rows = []
        for record in stage_records + cb.records:
            model.set_parameters(str(output / record["checkpoint"]))
            for row in evaluate_cases(model, sim, dev_cases):
                rows.append(dict(scheduled_episodes=record["scheduled_episodes"],
                                 actual_episodes=record["actual_episodes"], **row))
        result = dict(status="COMPLETED", seed=seed, architecture=architecture, pooling=pooling, order=order, repr=repr, start=start, il_case_base=il_cases, ppo_case_base=ppo_cases,
                      best_il_origin=trainer.best_origin, selection=trainer.selection,
                      il_seconds=il_seconds, ppo_seconds=ppo_seconds, ppo_episodes=cb.completed,
                      ppo_updates=int(model._n_updates), ppo_timesteps=int(model.num_timesteps),
                      budget_timesteps=budget, final_checkpoint=cb.records[-1]["checkpoint"], contract=cfg,
                      il_model_sha256=sha256(il_path.with_suffix(".zip")),
                      expert_cache=dict(key=cache, status=expert_status),
                      demonstration_sha256=sha256(output / "expert_ilqr.npz"),
                      updates_sha256=sha256(output / "ppo-updates.jsonl"))
        return finish_run(output, manifest, result, rows, stage_records + cb.records, dev_cases, 0)
    except BaseException:
        if manifest["status"] == "RUNNING":
            finish_run(output, manifest, {"status": "FAILED", "error": traceback.format_exc()}, [], [], dev_cases, 1)
        raise
    finally:
        for item in (env, trainer and trainer.train_env, trainer and trainer.imitation_env):
            if item is not None:
                item.close()
        append_registry(manifest, output)


def resume(config_path, output, seed, machine, resume_from, target, pooling, order, representation, start):
    """Resume a saved PPO policy and optimizer on fresh, non-overlapping training cases."""
    from stable_baselines3.common.save_util import load_from_zip_file
    from stable_baselines3.common.utils import get_schedule_fn
    from crowd_nav.utils.schedule import schedule
    from .provenance import write_json
    output, resume_from = Path(output).resolve(), Path(resume_from).resolve(strict=True)
    paths = [Path(config_path).resolve()] + [NATIVE / "configs" / name for name in
             ("sim_benchmark.yaml", "train_benchmark.yaml", "policy.yaml", "robot_ilqr_benchmark.yaml")]
    if yaml_file(paths[0]) != FULL or seed not in range(101, 106) or target < 3000:
        raise ValueError("Expected original full contract, seed 101–105, and target >= 3000")
    if torch.cuda.is_available():
        raise RuntimeError("Use CPU only")
    use_pooling(pooling, order, representation, future="none")
    manifest = start_run(output, paths, machine=machine, seed=seed, device="cpu", command=sys.argv)
    env = None
    try:
        sim = yaml_file(paths[1])
        seed_all(seed)
        # Saved zip has no environment counters; advance each rank beyond all 2995 prior episodes.
        env = make_train_env(sim, seed=case_bases(seed)[1] + 3000, n_envs=6, start=start, n_past=4)
        lr = schedule(warmup_ratio=0.0, max_lr=yaml_file(paths[2])["rl"]["rl_learning_rate"], min_lr=1e-6)
        schedules = {"learning_rate": lr, "lr_schedule": lr, "clip_range": get_schedule_fn(0.2)}
        data, params, _ = load_from_zip_file(str(resume_from), device="cpu", custom_objects=schedules)
        if data["_total_timesteps"] != 10000000 or data["ent_coef"] != 0.01 or not params["policy.optimizer"]["state"]:
            raise ValueError("Unexpected original PPO schedule or missing optimizer state")
        model = PPO.load(str(resume_from), env=env, device="cpu", force_reset=True, custom_objects=schedules)
        for name, value in model.policy.state_dict().items():
            if not torch.equal(value.cpu(), params["policy"][name].cpu()):
                raise RuntimeError(f"Loaded policy mismatch: {name}")
        loaded_optimizer = model.policy.optimizer.state_dict()
        saved_optimizer = params["policy.optimizer"]
        if loaded_optimizer["param_groups"] != saved_optimizer["param_groups"]:
            raise RuntimeError("Loaded optimizer groups differ from checkpoint")
        for key, state in saved_optimizer["state"].items():
            for name, value in state.items():
                loaded = loaded_optimizer["state"][key][name]
                if not (torch.equal(loaded.cpu(), value.cpu()) if torch.is_tensor(value) else loaded == value):
                    raise RuntimeError(f"Loaded optimizer mismatch: {key} {name}")
        if arm_of(model.policy.features_extractor) != arm_name(pooling, order, representation):
            raise ValueError("Unexpected policy architecture")
        print(f"Loaded policy parameters identical; optimizer states={len(model.policy.optimizer.state)}; "
              f"timesteps={model.num_timesteps}; budget={data['_total_timesteps']}; episodes=2995", flush=True)
        model.__class__ = LoggedPPO
        model.metric_path = str(output / "ppo-updates.jsonl")
        cb = LongCheckpoints(output, target, target + 5, 200)
        cb.completed = 2995
        cb.next_checkpoint = 3000 if target > 3000 else target
        cb.initial = [p.detach().cpu().clone() for p in model.policy.parameters()]
        budget = int(data["_total_timesteps"])
        model.learn(total_timesteps=budget - model.num_timesteps, callback=cb,
                    reset_num_timesteps=False, log_interval=1, progress_bar=False)
        if cb.completed < target or not cb.records:
            raise RuntimeError(f"Stopped at {cb.completed} before target {target}")
        if cb.records[-1]["actual_episodes"] != cb.completed:
            cb.record(cb.completed)
        checkpoint = output / cb.records[-1]["checkpoint"]
        result = dict(status="COMPLETED", seed=seed, ppo_episodes=cb.completed,
                      source_sha256=sha256(resume_from), final_checkpoint=checkpoint.name,
                      checkpoint_sha256=sha256(checkpoint), records=cb.records,
                      original_schedule_steps=budget,
                      restart_note="Environment, RNG and partial rollout are not in the source checkpoint; fresh non-overlapping cases used.")
        write_json(output / "training.json", result)
        return result
    except BaseException:
        write_json(output / "training-failure.json", {"error": traceback.format_exc()})
        raise
    finally:
        if env is not None:
            env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--machine", required=True)
    parser.add_argument("--pooling", choices=sorted(POLICIES), default="mean")
    parser.add_argument("--order", choices=["st", "ts"], default="st", help="ts: temporal block per person first")
    parser.add_argument("--repr", choices=["world", "ego"], default="world",
                        help="ego: tokens in the robot frame, human velocity relative to the robot")
    parser.add_argument("--start", choices=["circle", "converge"], default="circle",
                        help="converge: odd IL/PPO training cases use env.ConvergeStartCrowdSim's converging start")
    parser.add_argument("--future", choices=["none", "cv", "learn"], default="none")
    parser.add_argument("--hist-mult", type=int, choices=[1, 2], default=1)
    parser.add_argument("--architecture", choices=["bearing", "gap"])
    parser.add_argument("--expert-cache")
    parser.add_argument("--expert-state")
    parser.add_argument("--resume-from")
    parser.add_argument("--ppo-target", type=int)
    args = parser.parse_args()
    if args.resume_from and args.architecture:
        parser.error("H8 trains from scratch")
    if args.resume_from:
        if (args.pooling, args.order, args.repr, args.start, args.future, args.hist_mult) not in (("max", "ts", "world", "converge", "none", 1), ("mean", "st", "world", "circle", "none", 1)) or args.ppo_target is None:
            parser.error("Resume requires the original tsmaxcs or B settings and --ppo-target")
        print(json.dumps(resume(args.config, args.output, args.seed, args.machine, args.resume_from, args.ppo_target, args.pooling, args.order, args.repr, args.start)), flush=True)
        sys.exit(0)
    if args.ppo_target is not None:
        parser.error("--ppo-target requires --resume-from")
    result = run(args.config, args.output, args.seed, args.machine, args.pooling, args.order, args.repr, args.start,
                 args.future, args.hist_mult, args.expert_cache, args.expert_state, args.architecture)
    print(json.dumps({k: result[k] for k in ("status", "pooling", "order", "repr", "start", "best_il_origin", "ppo_episodes",
                                             "final_checkpoint")}))

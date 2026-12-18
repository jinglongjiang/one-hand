"""Shared ST² development entry point for value pretraining, RL and validation."""
import argparse
import configparser
import hashlib
import json
import os
from pathlib import Path
import sys
import time
import traceback

import torch
import yaml
from crowd_sim.envs.crowd_sim import CrowdSim
from crowd_sim.envs.utils.robot import Robot

from p4.run import ROOT, dump, now, registry, seed_all, verify_source
from p4.prototypes.st2.model import RepairedST2
from p4.prototypes.st2.policy import RepairedPolicy
from p4.prototypes.st2.training import train as train_values
from p4.prototypes.st2.validation import audited_reset, validate


def mother_policy(ini, gamma, time_step):
    return RepairedPolicy(ini, gamma, time_step, RepairedST2())


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def environment(config, make_policy=mother_policy, *, robot_visible=False):
    """Make the five-person P4 environment. W5 may request visible demonstrations."""
    ini = configparser.RawConfigParser()
    path = ROOT / config['env']
    with path.open() as stream:
        ini.read_file(stream)
    if ini.getboolean('robot', 'visible'):
        raise ValueError('expected the P4 invisible-robot source configuration')
    ini.set('env', 'val_size', '500')
    ini.set('robot', 'visible', str(robot_visible))
    env = CrowdSim()
    env.configure(ini)
    robot = Robot(ini, 'robot')
    if (env.train_val_sim != 'circle_crossing' or env.human_num != 5 or env.circle_radius != 4
            or env.time_step != .25 or env.time_limit != 25 or robot.visible != robot_visible
            or robot.radius != .3 or ini.getfloat('humans', 'radius') != .3
            or ini.get('humans', 'policy') != 'orca' or env.case_capacity['val'] != 1000
            or env.case_capacity['test'] != 1000):
        raise ValueError('environment differs from the five-human P4 contract')
    policy = make_policy(ini, config['gamma'], env.time_step)
    if policy.query_env or not policy.multiagent_training:
        raise ValueError('expected a multiagent policy with observable-state lookahead')
    robot.set_policy(policy)
    env.set_robot(robot)

    def forbid_lookahead(*args, **kwargs):
        raise AssertionError('simulator counterfactual requested')

    real_step = env.step

    def step(action, update=True):
        if not update:
            forbid_lookahead()
        return real_step(action)

    env.step = step
    env.onestep_lookahead = forbid_lookahead
    return env, policy


def train(env, policy, config, output, *, rows_for_episode=None, update_batch=None):
    """Collect seed and initial state evidence before every real training episode."""
    reset = env.reset

    def training_reset(phase, case):
        if phase != 'train':
            raise ValueError('only train cases may enter replay')
        observation, audit = audited_reset(reset, env, phase, case)
        env.last_training_reset = dict(case_id=case, seed=audit['seed'],
                                       initial_sha256=audit['initial_sha256'])
        return observation

    env.reset = training_reset
    try:
        return train_values(env, policy, config, output, rows_for_episode=rows_for_episode,
                            update_batch=update_batch)
    finally:
        env.reset = reset


def check_split(config):
    kind = config['kind']
    if config['seed'] not in (42, 47, 48) or kind not in ('dev', 'smoke'):
        raise ValueError('the shared development contract requires seed 42/47/48 and dev or smoke')
    if not 0 <= config['rl_episodes'] <= 10000 or config['il_episodes'] < 1 or config['il_epochs'] < 1:
        raise ValueError('invalid IL or RL episode budget')
    demonstration = range(config['il_start'], config['il_start'] + config['il_episodes'])
    online = range(config['online_start'], config['online_start'] + config['rl_episodes'])
    cases = range(config['validation_start'], config['validation_start'] + config['validation_episodes'])
    if min(demonstration.start, online.start, cases.start) < 0 or set(demonstration).intersection(online):
        raise ValueError('invalid or overlapping training ranges')
    if kind == 'dev':
        if config['validation_phase'] != 'val' or cases != range(500):
            raise ValueError('development validation requires val 0..499')
    elif (config['validation_phase'] != 'train' or not cases
          or set(cases).intersection(demonstration) or set(cases).intersection(online)):
        raise ValueError('smoke validation requires separate training cases')
    return cases


def cli(factories, *, rows_for_episode=None, update_batch=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config', required=True, type=Path)
    parser.add_argument('--arm', required=True, choices=tuple(factories))
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--machine', choices=('local', 'school', 'laptop', '4090'), default='local')
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cpu')
    args = parser.parse_args()
    rev = verify_source()
    config = yaml.safe_load(args.config.read_text())
    cases = check_split(config)
    output = args.output.resolve()
    if output == ROOT or ROOT in output.parents:
        parser.error('artifacts must be outside the repository')
    output.mkdir(parents=True, exist_ok=False)
    result = {}
    manifest = dict(status='RUNNING', exit_code=None, git_hash=rev, kind=config['kind'],
                    arm=args.arm, machine=args.machine, seed=config['seed'], config=config,
                    config_path=str(args.config.resolve()), config_sha256=sha256(args.config),
                    env_sha256=sha256(ROOT / config['env']), command=sys.argv, start_time=now(),
                    pid=os.getpid(), start_ticks=int(Path('/proc/self/stat').read_text().rsplit(')', 1)[1].split()[19]),
                    device=args.device, cpu_threads=1, torch=str(torch.__version__), result=result)
    dump(output / 'manifest.json', manifest)
    start = time.monotonic()
    try:
        seed_all(config['seed'], 1, args.device)
        env, policy = environment(config, factories[args.arm])
        policy.set_device(args.device)
        result['parameters'] = sum(p.numel() for p in policy.model.parameters())
        progress = train(env, policy, config, output, rows_for_episode=rows_for_episode,
                         update_batch=update_batch)
        result['training'] = {key: value for key, value in progress.items()
                              if key not in ('config', 'episodes', 'il_epochs')}
        result['checkpoints'] = {name: sha256(output / name) for name in ('il.pt', 'final.pt')}
        dump(output / 'manifest.json', manifest)
        policy.set_phase('val')
        policy.set_device('cpu')  # validate() is CPU-only
        for checkpoint, stage in [('il.pt', 'il_validation'), ('final.pt', 'validation')]:
            policy.model.load_state_dict(torch.load(output / checkpoint, map_location='cpu', weights_only=True))
            result[stage] = validate(env, policy, output / stage, case_ids=cases,
                                     phase=config['validation_phase'])

        def case_keys(stage):
            with (output / stage / 'episodes.jsonl').open() as stream:
                return [(row['case_id'], row['seed'], row['initial_sha256'])
                        for row in map(json.loads, stream)]
        if case_keys('validation') != case_keys('il_validation'):
            raise RuntimeError('IL and RL checkpoints did not see identical initial cases')
        manifest.update(status='COMPLETED', exit_code=0)
    except BaseException:
        manifest.update(status='FAILED', exit_code=1, error=traceback.format_exc())
        raise
    finally:
        manifest.update(end_time=now(), elapsed_seconds=time.monotonic() - start)
        dump(output / 'manifest.json', manifest)
        registry(manifest, output)
        dump(output / 'completion.json', manifest)


if __name__ == '__main__':
    cli({'mother': mother_policy})

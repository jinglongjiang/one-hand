"""Run upstream training unchanged, with frozen configs and per-case evaluation."""

import argparse
import configparser
import csv
import datetime
import fcntl
import hashlib
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import time
import traceback

ROOT = Path(__file__).resolve().parents[1]
UPSTREAM = ROOT / 'third_party/CrowdNav'


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def dump(path, obj):
    path = Path(path)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(obj, indent=2, allow_nan=False) + '\n')
    temporary.replace(path)


def verify_source():
    dirty = subprocess.check_output(['git', '-C', str(ROOT), 'status', '--porcelain'], text=True)
    if dirty:
        raise RuntimeError('Refusing dirty worktree:\n' + dirty)
    for row in json.loads((ROOT / 'third_party/manifest.json').read_text()):
        actual = hashlib.sha256((ROOT / row['path']).read_bytes()).hexdigest()
        if actual != row['sha256']:
            raise RuntimeError('Upstream file changed: ' + row['path'])
    return subprocess.check_output(['git', '-C', str(ROOT), 'rev-parse', 'HEAD'], text=True).strip()


def load_config(path):
    import yaml
    config = yaml.safe_load(Path(path).read_text())
    training, evaluation = config['training'], config['evaluation']
    assert training['human_num'] == 5 and training['scene'] == 'circle_crossing'
    assert training['circle_radius'] == 4 and not training['robot_visible']
    assert not evaluation['robot_visible'] and config['query_env'] is True
    expected = [('circle_crossing', 5, 4, 10), ('square_crossing', 10, 4, 10),
                ('circle_crossing', 10, 4, 10), ('square_crossing', 20, 4, 10),
                ('circle_crossing', 12, 6, 10), ('square_crossing', 20, 4, 14)]
    observed = [(s['rule'], s['humans'], s['circle_radius'], s['square_width']) for s in evaluation['scenes']]
    assert observed == expected and evaluation['case_start'] == 0
    assert len(set(config['seeds'])) >= 3
    if config['kind'] == 'formal':
        assert evaluation['episodes'] == 500
    else:
        assert config['kind'] == 'smoke' and evaluation['episodes'] == 2
    return config


def prepare_ini(config, directory):
    directory.mkdir()
    parsers = {}
    for name in ('env', 'policy', 'train'):
        parser = configparser.RawConfigParser()
        parser.read(str(UPSTREAM / ('crowd_nav/configs/' + name + '.config')))
        parsers[name] = parser
    tr = config['training']
    updates = {'env': [('env', 'val_size', tr['validation_episodes']),
                       ('env', 'test_size', config['evaluation']['episodes'])],
               'policy': [('action_space', 'query_env', 'true')],
               'train': [('imitation_learning', 'il_episodes', tr['il_episodes']),
                         ('imitation_learning', 'il_epochs', tr['il_epochs']),
                         ('trainer', 'batch_size', tr['batch_size'])]}
    for key in ('train_episodes', 'train_batches', 'evaluation_interval', 'checkpoint_interval'):
        updates['train'].append(('train', key, tr[key]))
    for name, rows in updates.items():
        for section, key, value in rows:
            parsers[name].set(section, key, str(value))
    for name, parser in parsers.items():
        with (directory / (name + '.config')).open('w') as stream:
            parser.write(stream)


def seed_all(seed, threads, device):
    import numpy as np
    import torch
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(threads)
    if device == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA requested but unavailable; no CPU fallback')


def train(config, args, output):
    from crowd_nav.train import main as upstream_main
    prepare_ini(config, output / 'configs')
    argv = ['train.py', '--policy', 'sarl', '--output_dir', str(output / 'model')]
    for name in ('env', 'policy', 'train'):
        argv += ['--' + name + '_config', str(output / ('configs/' + name + '.config'))]
    if args.device == 'cuda':
        argv += ['--gpu']
    saved = sys.argv
    try:
        sys.argv = argv
        upstream_main()
    finally:
        sys.argv = saved
    weights = output / 'model/rl_model.pth'
    if not weights.is_file():
        raise RuntimeError('Upstream did not produce final checkpoint')
    from p4.progress import write_curve
    curve = write_curve(output / 'model/output.log', output / 'learning-curve.csv')
    return {'checkpoint': str(weights), 'checkpoint_sha256': hashlib.sha256(weights.read_bytes()).hexdigest(),
            'ini_sha256': {name: hashlib.sha256((output / 'model' / (name + '.config')).read_bytes()).hexdigest()
                           for name in ('env', 'policy', 'train')},
            'rl_episodes': config['training']['train_episodes'], 'il_episodes': config['training']['il_episodes'],
            'validation_curve': curve}


def evaluate(config, args, output):
    import torch
    from crowd_sim.envs.crowd_sim import CrowdSim
    from crowd_sim.envs.utils.robot import Robot
    from crowd_nav.policy.sarl import SARL
    from p4.trace import Trace
    model_dir = Path(args.model_dir).resolve()
    checkpoint = model_dir / 'rl_model.pth'
    training_manifest = json.loads((model_dir.parent / 'manifest.json').read_text())
    if training_manifest['status'] != 'COMPLETED' or training_manifest['exit_code'] != 0:
        raise RuntimeError('Training did not complete successfully')
    if training_manifest['seed'] != args.seed or training_manifest['config'] != config:
        raise RuntimeError('Training seed/config differs from evaluation provenance')
    checkpoint_hash = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
    if checkpoint_hash != training_manifest['result']['checkpoint_sha256']:
        raise RuntimeError('Training checkpoint hash changed')
    for name, expected_hash in training_manifest['result']['ini_sha256'].items():
        if hashlib.sha256((model_dir / (name + '.config')).read_bytes()).hexdigest() != expected_hash:
            raise RuntimeError('Training INI hash changed: ' + name)
    policy_config = configparser.RawConfigParser()
    policy_config.read(str(model_dir / 'policy.config'))
    assert policy_config.getboolean('action_space', 'query_env') == config['query_env']
    outcomes = []
    for scene in config['evaluation']['scenes']:
        env_config = configparser.RawConfigParser()
        env_config.read(str(model_dir / 'env.config'))
        for key, value in [('test_sim', scene['rule']), ('human_num', scene['humans']),
                           ('circle_radius', scene['circle_radius']), ('square_width', scene['square_width'])]:
            env_config.set('sim', key, str(value))
        assert not env_config.getboolean('robot', 'visible')
        policy = SARL()
        policy.configure(policy_config)
        policy.set_device(torch.device(args.device))
        policy.get_model().load_state_dict(torch.load(str(checkpoint), map_location=args.device))
        policy.set_phase('test')
        env = CrowdSim()
        env.configure(env_config)
        robot = Robot(env_config, 'robot')
        robot.set_policy(policy)
        env.set_robot(robot)
        policy.set_env(env)
        trace = Trace(env, output / 'cases.jsonl')
        counts = {'ReachGoal': 0, 'Collision': 0, 'Timeout': 0}
        scene_start = time.monotonic()
        for case in range(config['evaluation']['episodes']):
            observation = env.reset('test', case)
            trace.begin(case, scene['name'])
            done = False
            while not done:
                action = robot.act(observation)
                observation, reward, done, info = env.step(action)
                trace.step(action, reward, done, info)
            summary = trace.finish()
            counts[summary['outcome']] += 1
        assert sum(counts.values()) == config['evaluation']['episodes']
        row = dict(scene=scene['name'], counts=counts, elapsed_seconds=time.monotonic() - scene_start)
        outcomes.append(row)
        dump(output / 'metrics.json', outcomes)
        print(json.dumps(row), flush=True)
    return {'scenes': outcomes, 'checkpoint': str(checkpoint),
            'checkpoint_sha256': checkpoint_hash, 'training_git_hash': training_manifest['git_hash']}


def registry(manifest, output):
    path = ROOT / 'results/registry.csv'
    path.parent.mkdir(exist_ok=True)
    fields = ['run_id', 'git_hash', 'config', 'seed', 'machine', 'status', 'SR', 'CR', 'TR', 'artifacts']
    row = dict(run_id=output.name, git_hash=manifest['git_hash'], config=manifest['config_path'],
               seed=manifest['seed'], machine=manifest['machine'], status=manifest['status'], artifacts=str(output))
    scenes = manifest.get('result', {}).get('scenes', [])
    if scenes:
        counts = {k: sum(s['counts'][k] for s in scenes) for k in ('ReachGoal', 'Collision', 'Timeout')}
        total = sum(counts.values())
        row.update(SR=counts['ReachGoal']/total, CR=counts['Collision']/total, TR=counts['Timeout']/total)
    with path.open('a+') as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        stream.seek(0, 2)
        writer = csv.DictWriter(stream, fieldnames=fields)
        if stream.tell() == 0:
            writer.writeheader()
        writer.writerow(row)
        stream.flush()
        os.fsync(stream.fileno())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('mode', choices=['train', 'eval'])
    parser.add_argument('--config', required=True)
    parser.add_argument('--seed', type=int, required=True)
    parser.add_argument('--run-dir', required=True)
    parser.add_argument('--model-dir')
    parser.add_argument('--machine', choices=['local', 'school', '4090', 'laptop'], required=True)
    parser.add_argument('--device', choices=['cpu', 'cuda'], default='cpu')
    args = parser.parse_args()
    git_hash = verify_source()
    config = load_config(args.config)
    assert args.seed in config['seeds']
    if args.mode == 'eval' and not args.model_dir:
        parser.error('--model-dir required for eval')
    output = Path(args.run_dir).resolve()
    if output == ROOT or ROOT in output.parents:
        raise ValueError('Run artifacts must be outside the git repository')
    output.mkdir(parents=True, exist_ok=False)
    manifest = dict(git_hash=git_hash, config_path=str(Path(args.config).resolve()), config=config,
                    seed=args.seed, machine=args.machine, command=sys.argv, start_time=now(), end_time=None,
                    pid=os.getpid(), start_ticks=int(Path('/proc/self/stat').read_text().rsplit(')', 1)[1].split()[19]),
                    exit_code=None, mode=args.mode, device=args.device, status='RUNNING',
                    requirements_lock=(ROOT / 'requirements.lock').read_text(), python=sys.version,
                    information='query_env=true: privileged ORCA successor; evaluation robot invisible')
    dump(output / 'manifest.json', manifest)
    exit_code = 1
    try:
        seed_all(args.seed, config['threads'], args.device)
        import torch
        manifest['runtime'] = dict(torch=torch.__version__, intra_threads=torch.get_num_threads(),
                                   interop_threads=torch.get_num_interop_threads(),
                                   omp_threads=os.environ.get('OMP_NUM_THREADS'),
                                   blas_threads=os.environ.get('OPENBLAS_NUM_THREADS'))
        dump(output / 'manifest.json', manifest)
        manifest['result'] = (train if args.mode == 'train' else evaluate)(config, args, output)
        exit_code = 0
    except BaseException:
        manifest['error'] = traceback.format_exc()
        raise
    finally:
        manifest.update(exit_code=exit_code, end_time=now(), status='COMPLETED' if exit_code == 0 else 'FAILED')
        dump(output / 'manifest.json', manifest)
        registry(manifest, output)
        dump(output / 'completion.json', manifest)


if __name__ == '__main__':
    main()

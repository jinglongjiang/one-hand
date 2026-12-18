"""Evaluate a B checkpoint using KinematicRL's original mixed evaluator."""
import argparse
import hashlib
import json
from pathlib import Path
import torch
from stable_baselines3 import PPO
from crowd_nav.config.robot_ilqr_config import setup_robot_ilqr_config
from crowd_nav.evaluator import Evaluator
from crowd_sim import make_env
from crowd_sim.wrappers import pastObsWrapper_fn
from p4.prototypes.kinematic_handoff.run import NATIVE, yaml_file

p = argparse.ArgumentParser()
p.add_argument('--seed', type=int, required=True, choices=range(101, 106))
p.add_argument('--episodes', type=int, required=True, choices=(2, 500))
p.add_argument('--output', type=Path, required=True)
a = p.parse_args()
torch.set_num_threads(1)
run = Path('/home/abc/temp/paper4-transformer/p0/B/results-full/runs') / f'full-s{a.seed}'
info = json.loads((run / 'result.json').read_text())
assert info['status'] == 'COMPLETED' and info['seed'] == a.seed
ckpt = run / info['final_checkpoint']
assert not a.output.exists(), a.output
config = yaml_file(NATIVE / 'configs/sim_benchmark.yaml')
assert config['Sim']['human_range'] == [5] and config['Sim']['fixed_goal'] and not config['Robot']['common']['visible']
setup_robot_ilqr_config(str(NATIVE / 'configs/robot_ilqr_benchmark.yaml'))
a.output.mkdir(parents=True)
(a.output / 'manifest.json').write_text(json.dumps({'seed': a.seed, 'episodes': a.episodes, 'rule': 'mixed', 'checkpoint': str(ckpt), 'sha256': hashlib.sha256(ckpt.read_bytes()).hexdigest(), 'config_sha256': hashlib.sha256((NATIVE / 'configs/sim_benchmark.yaml').read_bytes()).hexdigest()}, indent=2) + '\n')
env = make_env(config=config, render_mode='train', wrappers=[pastObsWrapper_fn(n_past=4)])()
evaluator = Evaluator(eval_env=env, model=PPO.load(ckpt, device='cpu'), out_dir=str(a.output))
evaluator.eval_episodes = a.episodes
evaluator.evaluate(rule='mixed', render=False)
assert evaluator.data is not None and 0 <= evaluator.success_rate <= 1 and 0 <= evaluator.collision_rate <= 1
print(json.dumps(evaluator.data, indent=2), flush=True)
env.close()

"""Evaluate existing KinematicRL checkpoints on the frozen six scenes."""

import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
import subprocess
import time

import numpy as np
import torch
from stable_baselines3 import PPO

from crowd_sim.crowd_sim import CrowdSim
from crowd_sim.wrappers.obswrapper import PastObsStackingWrapper
from p4.evaluation import SCENES, run_scenes
from .run import yaml_file
from .varying import VisibleHumanMask, encode_varying


class FrozenSceneCrowdSim(CrowdSim):
    def _reset_robot(self):
        if not self.fixed_goal:
            raise ValueError('Frozen scenes require a fixed robot start and goal')
        self.robot.set(px=0., py=-self.circle_radius, gx=0., gy=self.circle_radius,
                       vx=0., vy=0., theta=np.pi / 2)


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def evaluate(checkpoint, sim_path, out, *, smoke, expected_sha256):
    checkpoint, sim_path, out = Path(checkpoint), Path(sim_path), Path(out)
    if sha256(checkpoint) != expected_sha256:
        raise ValueError('Checkpoint hash does not match the frozen contract')
    sim = yaml_file(sim_path)
    if (sim['Robot']['common']['visible'] is not False or sim['Robot']['order'] != 2
            or sim['Robot']['common']['kinematics'] != 'nonholonomic'
            or sim['Human']['policy']['name'] != 'orca'
            or sim['Sim']['fixed_goal'] is not True
            or sim['Sim']['time_limit'] != 25 or sim['Sim']['time_step'] != 0.25):
        raise ValueError('Unexpected native environment contract')
    if not smoke and subprocess.check_output(['git', 'status', '--porcelain'], text=True).strip():
        raise ValueError('Formal evaluation requires a clean committed source tree')
    out.mkdir(parents=True, exist_ok=False)
    model = PPO.load(checkpoint, device='cpu')
    policy = model.policy
    policy.set_training_mode(False)
    encoder = policy.features_extractor
    if encoder.n_past != 4 or encoder.max_human_num != 5:
        raise ValueError('Unexpected checkpoint encoder')
    encoder.forward_method = lambda obs: encode_varying(encoder, obs, 20)
    config = {'kind': 'smoke' if smoke else 'formal', 'evaluation': {
        'robot_visible': False, 'case_start': 0, 'episodes': 2 if smoke else 500,
        'scenes': [dict(zip(('name', 'rule', 'humans', 'circle_radius', 'square_width'), s)) for s in SCENES]}}
    manifest = {'checkpoint_sha256': sha256(checkpoint), 'sim_sha256': sha256(sim_path),
                'source_commit': subprocess.check_output(['git', 'rev-parse', 'HEAD'], text=True).strip(),
                'mode': config['kind'], 'native_phase': 'val' if smoke else 'test',
                'scene_seed_offset': 100 if smoke else 1000, 'config': config}
    (out / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    envs = []

    def factory(scene):
        settings = deepcopy(sim)
        settings['Sim'].update(human_range=[scene['humans']], max_human_num=20,
                               circle_radius=scene['circle_radius'], square_width=scene['square_width'])
        env = PastObsStackingWrapper(VisibleHumanMask(FrozenSceneCrowdSim(settings, render_mode='train')), n_past=4)
        envs.append(env)

        def episode(case):
            raw = env.unwrapped
            obs, _ = env.reset(options={'phase': 'val' if smoke else 'test',
                                        'test_case': case + 100 if smoke else case, 'rule': scene['rule']})
            if len(raw.humans) != scene['humans'] or raw.robot.visible:
                raise ValueError('Environment reset violated scene contract')
            agents = [raw.robot, *raw.humans]
            fields = ('px', 'py', 'vx', 'vy', 'radius', 'gx', 'gy', 'v_pref', 'theta')
            state = [[float(getattr(a, k)) for k in fields] for a in agents]
            state_hash = hashlib.sha256(json.dumps(state, separators=(',', ':'), allow_nan=False).encode()).hexdigest()
            distance, steps, inference = 0., 0, 0.
            trajectory = []
            while True:
                tick = time.monotonic()
                with torch.no_grad():
                    tensor = torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0)
                    action = policy._predict(tensor, deterministic=True).cpu().numpy()[0]
                inference += time.monotonic() - tick
                if action.shape != (2,) or not np.isfinite(action).all():
                    raise ValueError('Invalid action')
                action = np.clip(action, env.action_space.low, env.action_space.high)
                prev = np.array([raw.robot.px, raw.robot.py])
                trajectory.append({'robot': prev.tolist(), 'humans': [[float(h.px), float(h.py)] for h in raw.humans],
                                   'action': action.tolist()})
                obs, _, terminated, truncated, info = env.step(action)
                distance += float(np.linalg.norm(np.array([raw.robot.px, raw.robot.py]) - prev))
                steps += 1
                if terminated or truncated:
                    flags = {'ReachGoal': info['reachgoal'], 'Collision': info['collision'], 'Timeout': info['timeout']}
                    if sum(flags.values()) != 1 or bool(flags['Timeout']) != bool(truncated):
                        raise ValueError('Ambiguous termination')
                    outcome = next(k for k, v in flags.items() if v)
                    row = {'scene': scene['name'], 'case_id': case, 'outcome': outcome,
                           'time': float(raw.global_time), 'path_length': distance, 'steps': steps,
                           'inference_seconds': inference, 'initial_state_sha256': state_hash,
                           'scene_seed': case + (100 if smoke else 1000)}
                    if outcome != 'ReachGoal':
                        row['trajectory'] = trajectory
                    with (out / 'cases.jsonl').open('a') as stream:
                        stream.write(json.dumps(row, allow_nan=False) + '\n')
                    return row
        return episode

    try:
        rows = run_scenes(config, factory)
        (out / 'metrics.json').write_text(json.dumps(rows, indent=2, allow_nan=False) + '\n')
        completion = {'status': 'COMPLETED', 'manifest_sha256': sha256(out / 'manifest.json'),
                      'metrics_sha256': sha256(out / 'metrics.json'), 'cases_sha256': sha256(out / 'cases.jsonl')}
        (out / 'completion.json').write_text(json.dumps(completion, indent=2) + '\n')
    finally:
        for env in envs:
            env.close()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--sim', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--expected-sha256', required=True)
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    evaluate(args.checkpoint, args.sim, args.output, smoke=args.smoke, expected_sha256=args.expected_sha256)

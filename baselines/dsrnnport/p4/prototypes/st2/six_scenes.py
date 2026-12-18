"""Evaluate an existing repaired-ST² value checkpoint on the frozen six scenes (no training)."""
import argparse
import configparser
import hashlib
import json
import math
from pathlib import Path
import subprocess
import time
from unittest.mock import patch

import numpy as np
import torch
from crowd_sim.envs.crowd_sim import CrowdSim
from crowd_sim.envs.utils.robot import Robot
from crowd_sim.envs.utils.state import JointState
from crowd_sim.envs.utils.utils import point_to_segment_dist

from p4.evaluation import SCENES, run_scenes
from p4.run import ROOT, verify_source
from p4.prototypes.st2.model import RepairedST2
from p4.prototypes.st2.policy import RepairedPolicy
from p4.prototypes.st2.validation import _encoded, _snapshot

ENV_CONFIG = ROOT / 'third_party/CrowdNav/crowd_nav/configs/env.config'
ENV_SHA256 = '05f69dccb55fec4b776c97c7cd367840e12ac3d6259313ce4f84c50950670f0c'  # W3 training env
GAMMA = 0.9  # W3 shared dev contract; CrowdNav discounts by gamma ** (t * time_step * v_pref)
T, H, HF = 100, 20, 109  # p0/A/TRAJ_FORMAT.md


def first_collision(robot, action, humans, dt):
    """Index of the first human CrowdSim.step (holonomic) would flag, else None."""
    for i, h in enumerate(humans):
        px, py = h.px - robot.px, h.py - robot.py
        ex, ey = px + (h.vx - action.vx) * dt, py + (h.vy - action.vy) * dt
        if point_to_segment_dist(px, py, ex, ey, 0, 0) - h.radius - robot.radius < 0:
            return i
    return None


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def scene_env(scene, policy):
    """CrowdNav with the scene's rule/count/geometry; train_val_sim also set so val smoke uses the scene."""
    if sha256(ENV_CONFIG) != ENV_SHA256:
        raise ValueError('env.config differs from the W3 training environment')
    ini = configparser.RawConfigParser()
    ini.read(str(ENV_CONFIG))
    for key, value in [('test_sim', scene['rule']), ('train_val_sim', scene['rule']), ('human_num', scene['humans']),
                       ('circle_radius', scene['circle_radius']), ('square_width', scene['square_width'])]:
        ini.set('sim', key, str(value))
    ini.set('env', 'val_size', '500')
    ini.set('env', 'test_size', '500')
    if ini.getboolean('robot', 'visible') or ini.get('humans', 'policy') != 'orca':
        raise ValueError('expected invisible robot and ORCA humans')
    env = CrowdSim()
    env.configure(ini)
    robot = Robot(ini, 'robot')
    if env.time_step != .25 or env.time_limit != 25 or robot.radius != .3 or robot.visible:
        raise ValueError('environment differs from the P4 contract')
    robot.set_policy(policy)
    env.set_robot(robot)

    def forbid_lookahead(*args, **kwargs):
        raise AssertionError('simulator counterfactual requested')
    env.onestep_lookahead = forbid_lookahead
    return env


def audited_reset(env, phase, case):
    """Reset and return the actual numpy seed and initial-state hash (same encoding as W3 validation)."""
    calls = []
    original = np.random.seed
    with patch.object(np.random, 'seed', side_effect=lambda s: (calls.append(int(s)), original(s))):
        observation = env.reset(phase, case)
    expected = case + {'val': 0, 'test': env.case_capacity['val']}[phase]
    if calls != [expected]:
        raise RuntimeError(f'unexpected reset seeds for {phase} case {case}: {calls}')
    initial = _snapshot(env)
    return observation, expected, initial, hashlib.sha256(_encoded(initial)).hexdigest()


def evaluate(checkpoint, out, *, smoke, expected_sha256, device='cpu', label='st2_s42'):
    checkpoint, out = Path(checkpoint), Path(out)
    if sha256(checkpoint) != expected_sha256:
        raise ValueError('Checkpoint hash does not match the frozen contract')
    source = verify_source() if not smoke else subprocess.check_output(
        ['git', '-C', str(ROOT), 'rev-parse', 'HEAD'], text=True).strip()
    out.mkdir(parents=True, exist_ok=False)
    model = RepairedST2()
    model.load_state_dict(torch.load(checkpoint, map_location='cpu', weights_only=True))
    probe = configparser.RawConfigParser()
    probe.read(str(ENV_CONFIG))
    policy = RepairedPolicy(probe, GAMMA, .25, model)
    policy.set_phase('test')
    policy.set_device(device)
    if policy.query_env or policy.model.training or policy.kinematics != 'holonomic':
        raise ValueError('expected holonomic eval-mode policy without environment lookahead')
    phase, offset = ('val', 100) if smoke else ('test', 0)
    config = {'kind': 'smoke' if smoke else 'formal', 'evaluation': {
        'robot_visible': False, 'case_start': 0, 'episodes': 2 if smoke else 500,
        'scenes': [dict(zip(('name', 'rule', 'humans', 'circle_radius', 'square_width'), s)) for s in SCENES]}}
    manifest = {'checkpoint': str(checkpoint.resolve()), 'checkpoint_sha256': expected_sha256,
                'env_sha256': ENV_SHA256, 'source_commit': source, 'mode': config['kind'],
                'native_phase': phase, 'case_offset': offset, 'device': device, 'torch': torch.__version__,
                'gamma': GAMMA, 'label': label, 'policy': 'RepairedST2 holonomic 81 actions, query_env=False', 'config': config}
    (out / 'manifest.json').write_text(json.dumps(manifest, indent=2) + '\n')
    capture = {}
    model.spatial_encoder.layers[0].attn.attn_dropout.register_forward_hook(
        lambda m, i, o: capture.__setitem__('weights', o.detach()))  # depth-1 spatial attention, eval: no dropout
    raw_score = policy.score

    def score(*args):
        actions, scores = raw_score(*args)
        capture['scores'] = scores.detach()
        return actions, scores
    policy.score = score
    buffers = {}

    def factory(scene):
        env = scene_env(scene, policy)
        n, m = config['evaluation']['episodes'], scene['humans']
        arr = dict(steps=np.zeros(n, np.int16), robot=np.full((n, T + 1, 7), np.nan), action=np.full((n, T, 2), np.nan),
                   reward=np.full((n, T), np.nan), value=np.full((n, T), np.nan), attn_in=np.full((n, T, H), np.nan),
                   attn_ent=np.full((n, T), np.nan), visible=np.zeros((n, T), np.int8),
                   humans=np.full((n, HF, H, 5), np.nan), human_meta=np.full((n, H, 3), np.nan))
        rows = []
        buffers[scene['name']] = (arr, rows)
        robot_row = lambda r: [r.px, r.py, r.theta, r.vx, r.vy, r.gx, r.gy]
        human_rows = lambda: [[h.px, h.py, h.vx, h.vy, h.radius] for h in env.humans]

        def episode(k):
            native = k + offset
            observation, seed, initial, digest = audited_reset(env, phase, native)
            if len(env.humans) != m or env.robot.visible:
                raise ValueError('Environment reset violated scene contract')
            arr['human_meta'][k, :m] = [[h.gx, h.gy, h.v_pref] for h in env.humans]
            policy.reset()
            decisions, distance, ret, t, hit = [], 0., 0., 0, None
            while True:
                robot = env.robot
                arr['visible'][k, t] = m  # coordinates sensor observes every human
                arr['robot'][k, t] = robot_row(robot)
                arr['humans'][k, t, :m] = human_rows()
                capture.clear()
                tick = time.perf_counter()
                action = policy.predict(JointState(robot.get_full_state(), observation))
                decisions.append(time.perf_counter() - tick)
                if 'scores' in capture:  # absent when predict stops at the goal without scoring
                    best = int(capture['scores'].argmax())
                    w = capture['weights'].reshape(-1, 3, *capture['weights'].shape[1:])[best, -1].mean(0).cpu().double().numpy()
                    arr['value'][k, t] = float(capture['scores'][best])
                    arr['attn_in'][k, t, :m] = w.mean(0)
                    arr['attn_ent'][k, t] = float(-(w * np.log(np.clip(w, 1e-12, None))).sum(1).mean())
                arr['action'][k, t] = [action.vx, action.vy]
                hit = first_collision(robot, action, env.humans, env.time_step)
                before = (robot.px, robot.py)
                observation, reward, done, info = env.step(action)
                arr['reward'][k, t] = reward
                ret += GAMMA ** (t * env.time_step * robot.v_pref) * reward
                distance += math.hypot(robot.px - before[0], robot.py - before[1])
                t += 1
                if done:
                    break
            outcome = type(info).__name__
            if outcome not in ('ReachGoal', 'Collision', 'Timeout'):
                raise RuntimeError(f'unexpected terminal outcome: {outcome}')
            if (outcome == 'Collision') != (hit is not None):
                raise ValueError('Collision replica disagrees with simulator')
            arr['steps'][k], arr['robot'][k, t] = t, robot_row(env.robot)
            # Robot is invisible, so humans evolve independently of it; continue them exactly as CrowdSim.step.
            for f in range(t, HF):
                arr['humans'][k, f, :m] = human_rows()
                if f + 1 < HF:
                    acts = [h.act([o.get_observable_state() for o in env.humans if o is not h]) for h in env.humans]
                    for h, a in zip(env.humans, acts):
                        h.step(a)
            row = {'scene': scene['name'], 'case_id': k, 'native_phase': phase, 'native_case': native,
                   'seed': seed, 'scene_seed': seed, 'initial_state_sha256': digest, 'outcome': outcome,
                   'time': float(env.global_time), 'path_length': distance, 'steps': t,
                   'collided_human': hit, 'return': ret, 'policy': label, 'checkpoint_sha256': expected_sha256,
                   'inference_seconds': sum(decisions), 'decision_p50_ms': 1000 * float(np.median(decisions))}
            rows.append(row)
            with (out / 'cases.jsonl').open('a') as stream:
                stream.write(json.dumps(row, allow_nan=False) + '\n')
            return row
        return episode

    def flush(name):
        arr, rows = buffers.pop(name)
        shard = out / 'traj' / label / name / ('%03d-%03d' % (0, len(rows)))
        shard.mkdir(parents=True)
        with (shard / 'cases.jsonl').open('x') as stream:
            stream.writelines(json.dumps(r, allow_nan=False) + '\n' for r in rows)
        np.savez_compressed(shard / 'traj.npz', **arr)
        (shard / 'completion.json').write_text(json.dumps({'status': 'COMPLETED', 'cases': [0, len(rows) - 1], 'sha256': {
            f: sha256(shard / f) for f in ('cases.jsonl', 'traj.npz')}}, indent=2) + '\n')

    def save(rows):
        flush(rows[-1]['scene'])
        (out / 'metrics.json').write_text(json.dumps(rows, indent=2, allow_nan=False) + '\n')
        print(json.dumps(rows[-1]), flush=True)

    rows = run_scenes(config, factory, save)
    completion = {'status': 'COMPLETED', 'manifest_sha256': sha256(out / 'manifest.json'),
                  'metrics_sha256': sha256(out / 'metrics.json'), 'cases_sha256': sha256(out / 'cases.jsonl')}
    (out / 'completion.json').write_text(json.dumps(completion, indent=2) + '\n')
    return rows


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--expected-sha256', required=True)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--label', default='st2_s42')
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(1)
    evaluate(args.checkpoint, args.output, smoke=args.smoke, expected_sha256=args.expected_sha256,
             device=args.device, label=args.label)

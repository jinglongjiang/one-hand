"""Evaluate one original checkpoint on one scene, changing only robot visibility."""
import argparse
from collections import deque
import hashlib
import importlib.util
import json
import math
from pathlib import Path

import numpy as np
import torch
from crowd_sim.wrappers.obswrapper import PastObsStackingWrapper
from p4.evaluation import SCENES
from p4.prototypes.kinematic_handoff import traj_record as rec
from p4.prototypes.kinematic_handoff.varying import VisibleHumanMask


def attribution(window, dt):
    r, h = window[-1]
    nearest = int(np.argmin(np.linalg.norm(h[:, :2] - r[:2], axis=1)))
    rc = hc = 0.
    for r, h in list(window)[-math.ceil(.5 / dt):]:
        d = h[nearest, :2] - r[:2]
        norm = np.linalg.norm(d)
        if norm == 0:
            raise ValueError('Collision direction undefined: coincident centers')
        u = d / norm
        v = r[3] * np.array([np.cos(r[2]), np.sin(r[2])])
        rc += max(0., float(v @ u))
        hc += max(0., float(-h[nearest, 2:4] @ u))
    if rc + hc == 0:
        return 'undetermined'
    return 'robot' if rc / (rc + hc) >= .5 else 'human'


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--arm', required=True, choices=['tsmaxcs', 'B', 'mixed', 'sarl', 'dsrnn', 'pss', 'orca'])
    p.add_argument('--checkpoint')
    p.add_argument('--scene', required=True)
    p.add_argument('--baseline', type=Path, required=True)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--count', type=int, required=True)
    a = p.parse_args()
    torch.set_num_threads(1)
    scene = next(s for s in SCENES if s[0] == a.scene)
    baseline = [json.loads(x) for x in a.baseline.read_text().splitlines()]
    assert len(baseline) == 500 and [x['case_id'] for x in baseline] == list(range(500))
    sim = rec.yaml_file(rec.NATIVE / 'configs' / 'sim_benchmark.yaml')
    assert sim['Robot']['common']['visible'] is False
    assert sim['Human']['policy']['name'] == 'orca'
    sim['Robot']['common']['visible'] = True
    sim['Sim'].update(human_range=[scene[2]], max_human_num=20, circle_radius=scene[3], square_width=scene[4])
    if a.arm == 'orca':
        agent = rec.OrcaRobot(1., sim['Human'])
    elif a.arm in ('tsmaxcs', 'B'):
        agent = rec.Learned(a.checkpoint, baseline[0]['checkpoint_sha256'])
    else:
        path = Path('/home/abc/temp/paper4-transformer/p0/H6/auto-chain/eval-opponent.py')
        spec = importlib.util.spec_from_file_location('eval_opponent', path)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        assert rec.sha256(a.checkpoint) == baseline[0]['checkpoint_sha256']
        agent = mod.Agent(a.checkpoint, 'dsrnn_attnmax' if a.arm == 'dsrnn' else a.arm)
        if a.arm == 'dsrnn':
            agent.arm = 'dsrnn'
    env = PastObsStackingWrapper(VisibleHumanMask(rec.FrozenSceneCrowdSim(sim, render_mode='train')), n_past=4)
    raw = env.unwrapped
    rows = []
    try:
        for case in range(a.count):
            obs, _ = env.reset(options={'phase': 'test', 'test_case': case, 'rule': scene[1]})
            assert raw.robot.visible and len(raw.humans) == scene[2]
            fields = ('px', 'py', 'vx', 'vy', 'radius', 'gx', 'gy', 'v_pref', 'theta')
            states = [[float(getattr(x, f)) for f in fields] for x in [raw.robot, *raw.humans]]
            digest = hashlib.sha256(json.dumps(states, separators=(',', ':'), allow_nan=False).encode()).hexdigest()
            assert digest == baseline[case]['initial_state_sha256'], (a.arm, a.scene, case, digest)
            agent.reset(raw)
            window = deque(maxlen=math.ceil(.5 / raw.time_step))
            while True:
                r = raw.robot
                robot = np.array([r.px, r.py, r.theta, r.vx, r.vy])
                humans = np.array([[h.px, h.py, h.vx, h.vy, h.radius] for h in raw.humans])
                window.append((robot, humans))
                action, _, _, _ = agent.act(obs, raw)
                assert action.shape == (2,) and np.isfinite(action).all()
                obs, _, terminated, truncated, info = env.step(np.clip(action, env.action_space.low, env.action_space.high))
                if terminated or truncated:
                    flags = {'ReachGoal': info['reachgoal'], 'Collision': info['collision'], 'Timeout': info['timeout']}
                    assert sum(flags.values()) == 1 and bool(flags['Timeout']) == bool(truncated)
                    outcome = next(k for k, v in flags.items() if v)
                    rows.append({'case_id': case, 'initial_state_sha256': digest, 'outcome': outcome,
                                 'attribution': attribution(window, raw.time_step) if outcome == 'Collision' else None})
                    break
    finally:
        env.close()
    a.output.parent.mkdir(parents=True, exist_ok=True)
    with a.output.open('x') as f:
        json.dump(rows, f, allow_nan=False)
        f.write('\n')
    print(json.dumps({'arm': a.arm, 'scene': a.scene, 'cases': len(rows), 'outcomes': {k: sum(r['outcome'] == k for r in rows) for k in ('ReachGoal', 'Collision', 'Timeout')}, 'attribution': {k: sum(r['attribution'] == k for r in rows) for k in ('robot', 'human', 'undetermined')}}), flush=True)


if __name__ == '__main__':
    main()

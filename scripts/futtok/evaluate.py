"""Evaluate one checkpoint on one pre-registered six-scene development block."""
import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import PPO

from crowd_sim.wrappers.obswrapper import PastObsStackingWrapper
from p4.evaluation import SCENES
from p4.prototypes.kinematic_handoff.run import NATIVE, yaml_file
from p4.prototypes.kinematic_handoff.six_scenes import FrozenSceneCrowdSim, sha256
from p4.prototypes.kinematic_handoff.varying import VisibleHumanMask, encode_varying


def evaluate(checkpoint, scene_name, output, start=1000, stop=1100):
    if not 1000 <= start < stop <= 1100:
        raise ValueError("Cases must lie in the pre-registered 1000..1099 block")
    scene = next(s for s in SCENES if s[0] == scene_name)
    sim = yaml_file(NATIVE / 'configs' / 'sim_benchmark.yaml')
    sim['Sim'].update(human_range=[scene[2]], max_human_num=20, circle_radius=scene[3], square_width=scene[4])
    model = PPO.load(checkpoint, device='cpu')
    policy = model.policy
    policy.set_training_mode(False)
    enc = policy.features_extractor
    if enc.n_past not in (4, 8) or enc.max_human_num != 5:
        raise ValueError('Unexpected encoder')
    enc.forward_method = lambda obs: encode_varying(enc, obs, 20)
    env = PastObsStackingWrapper(VisibleHumanMask(FrozenSceneCrowdSim(sim, render_mode='train')), n_past=enc.n_past)
    raw = env.unwrapped
    rows = []
    try:
        for case in range(start, stop):
            obs, _ = env.reset(options={'phase':'test', 'test_case':case, 'rule':scene[1]})
            if len(raw.humans) != scene[2] or raw.robot.visible:
                raise ValueError('Unexpected scene')
            fields = ('px', 'py', 'vx', 'vy', 'radius', 'gx', 'gy', 'v_pref', 'theta')
            states = [[float(getattr(a, k)) for k in fields] for a in [raw.robot, *raw.humans]]
            state_hash = hashlib.sha256(json.dumps(states, separators=(',', ':'), allow_nan=False).encode()).hexdigest()
            while True:
                with torch.no_grad():
                    action = policy._predict(torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0), deterministic=True).cpu().numpy()[0]
                if action.shape != (2,) or not np.isfinite(action).all():
                    raise ValueError('Invalid action')
                obs, _, terminated, truncated, info = env.step(np.clip(action, env.action_space.low, env.action_space.high))
                if terminated or truncated:
                    flags = {'success':info['reachgoal'], 'collision':info['collision'], 'timeout':info['timeout']}
                    if sum(flags.values()) != 1 or bool(flags['timeout']) != bool(truncated):
                        raise ValueError('Ambiguous outcome')
                    rows.append({'scene':scene_name, 'case_id':case, 'scene_seed':case + 1000,
                                 'initial_state_sha256':state_hash, 'outcome':next(k for k,v in flags.items() if v)})
                    break
    finally:
        env.close()
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open('x') as f:
        json.dump({'checkpoint_sha256':sha256(checkpoint), 'rows':rows}, f, allow_nan=False)
        f.write('\n')
    print(json.dumps({'scene':scene_name, 'cases':len(rows), 'checkpoint_sha256':sha256(checkpoint)}), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--scene', required=True)
    parser.add_argument('--output', required=True)
    parser.add_argument('--start', type=int, default=1000)
    parser.add_argument('--stop', type=int, default=1100)
    args = parser.parse_args()
    torch.set_num_threads(1)
    evaluate(args.checkpoint, args.scene, args.output, args.start, args.stop)

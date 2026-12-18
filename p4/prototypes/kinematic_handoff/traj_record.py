"""Per-step trajectory recording on the frozen six scenes (diagnostic only; format in p0/A/TRAJ_FORMAT.md).

Same environment chain, resets and seeds as six_scenes.evaluate; adds robot/human states, value,
spatial attention, the colliding human, and a robot-independent human rollout to frame 108.
"""

import argparse
from copy import deepcopy
import hashlib
import json
import re
from pathlib import Path

import numpy as np
import torch

from crowd_sim.common.types import FullState, JointState
from crowd_sim.policy.orca import ORCA
from crowd_sim.wrappers.obswrapper import PastObsStackingWrapper
from p4.evaluation import SCENES
from .run import yaml_file, controller, NATIVE
from .six_scenes import FrozenSceneCrowdSim, sha256
from .varying import VisibleHumanMask, encode_varying, keep_nearest
from .pooling import ARMS, arm_of, order_of, pooling_of, repr_of

T, H, HF, GAMMA = 100, 20, 109, 0.99


def first_collision(robot, action, humans, dt, v_max=1.0, w_max=np.pi):
    """Index of the first human the simulator would flag, else None (crowd_sim.step logic)."""
    px, py, th, v, w = robot[:5]
    v1, w1 = np.clip(v + action[0] * dt, -v_max, v_max), np.clip(w + action[1] * dt, -w_max, w_max)
    for i, (hx, hy, hvx, hvy, hr) in enumerate(humans):
        rx, ry = hx - px, hy - py
        vx, vy = hvx - v1 * np.cos(w1 * dt + th), hvy - v1 * np.sin(w1 * dt + th)
        ex, ey = rx + vx * dt, ry + vy * dt
        sx, sy = ex - rx, ey - ry
        u = 0. if sx == 0 and sy == 0 else min(1., max(0., (-rx * sx - ry * sy) / (sx * sx + sy * sy)))
        if np.hypot(rx + u * sx, ry + u * sy) - hr - 0.3 < 0:
            return i
    return None


class Learned:
    def __init__(self, checkpoint, expected, arm=None, nearest_k=None):
        from stable_baselines3 import PPO
        if sha256(checkpoint) != expected:
            raise ValueError('Checkpoint hash does not match')
        self.policy = PPO.load(checkpoint, device='cpu').policy
        self.policy.set_training_mode(False)
        enc = self.policy.features_extractor
        if enc.n_past != 4 or enc.max_human_num not in (5, 10):
            raise ValueError('Unexpected checkpoint encoder')
        if arm is not None and arm_of(enc) != arm:
            raise ValueError(f'Checkpoint encoder is {arm_of(enc)}, expected {arm}')
        enc.forward_method = lambda obs: encode_varying(enc, obs, H)
        print(f'pooling: {pooling_of(enc)} order: {order_of(enc)} repr: {repr_of(enc)} ({type(enc).__name__})', flush=True)
        self.weights = None
        enc.spatial_encoder.attention.register_forward_hook(lambda m, i, o: setattr(self, 'weights', o[1]))
        self.sha, self.nearest_k = expected, nearest_k

    def reset(self, raw):
        pass

    def act(self, obs, raw):
        kept = None
        if self.nearest_k is not None:
            s, n, r = raw.sensor_mask, self.policy.features_extractor.n_past, raw.robot
            # PastObsStackingWrapper fills its buffer with the reset frame, so stacked frame j is sensor frame len-n+j >= 0
            masks = [s[max(0, len(s) - n + j)] for j in range(n)]
            distance = np.array([np.hypot(h.px - r.px, h.py - r.py) for h in raw.humans])
            obs, kept = keep_nearest(obs, masks, distance, self.nearest_k, H)
        with torch.no_grad():
            x = torch.as_tensor(obs, dtype=torch.float32).unsqueeze(0)
            action = self.policy._predict(x, deterministic=True).cpu().numpy()[0]
            weights = self.weights  # spatial attention of this forward, (frames, n, n) head-averaged
            value = float(self.policy.predict_values(x)[0, 0])
        m = len(raw.humans) if kept is None else kept
        a = weights[-1, :m, :m].numpy()  # padded slots are masked as keys but still issue queries; drop them
        # truncated slots are no longer people 0..m-1, so the per-person attention is not recorded
        return action, value, a.mean(0) if kept is None else None, float(-(a * np.log(np.clip(a, 1e-12, None))).sum(1).mean())


class ILQR:
    def __init__(self):
        from crowd_nav.config.robot_ilqr_config import setup_robot_ilqr_config
        robot = setup_robot_ilqr_config(str(NATIVE / 'configs' / 'robot_ilqr_benchmark.yaml'))
        sim = yaml_file(NATIVE / 'configs' / 'sim_benchmark.yaml')
        self.ctrl = controller(sim, yaml_file(NATIVE / 'configs' / 'policy.yaml'), robot)

    def reset(self, raw):
        self.ctrl.reinitialize()

    def act(self, obs, raw):
        action = self.ctrl.predict(np.array([raw.get_robot_state()]), np.array([raw.get_robot_goal()]), raw,
                                   deterministic=True, return_distribution=False)[0]
        return action, np.nan, None, np.nan


class OrcaRobot:
    """Native ORCA velocity command tracked by the second-order unicycle at its bounds.

    Time-optimal tracking: the commanded (v, w) is the fastest that can still stop at the target.
    """

    def __init__(self, v_pref, human_config):
        self.v_pref, self.cfg = v_pref, human_config

    def reset(self, raw):
        self.orca = ORCA()
        self.orca.configure(self.cfg)

    def act(self, obs, raw):
        r, dt = raw.robot, raw.time_step
        me = FullState(r.px, r.py, r.vx * np.cos(r.theta), r.vx * np.sin(r.theta), r.radius, r.gx, r.gy,
                       self.v_pref, r.theta)
        u = np.array(self.orca.predict(JointState(me, [h.get_observable_state() for h in raw.humans])))
        speed = np.linalg.norm(u)
        err = np.arctan2(u[1], u[0]) - r.theta if speed > 1e-6 else 0.
        err = np.arctan2(np.sin(err), np.cos(err))
        v_t = speed * max(np.cos(err), 0.)
        w_t = np.sign(err) * min(np.sqrt(2 * r.alpha_max * abs(err)), r.w_max)
        return np.array([np.clip((v_t - r.vx) / dt, -r.a_max, r.a_max),
                         np.clip((w_t - r.vy) / dt, -r.alpha_max, r.alpha_max)]), np.nan, None, np.nan


def record_scene(agent, name, scene, sim, cases, out, gamma=GAMMA):
    out.mkdir(parents=True, exist_ok=False)
    settings = deepcopy(sim)
    settings['Sim'].update(human_range=[scene[2]], max_human_num=H, circle_radius=scene[3], square_width=scene[4])
    env = PastObsStackingWrapper(VisibleHumanMask(FrozenSceneCrowdSim(settings, render_mode='train')), n_past=4)
    raw = env.unwrapped
    n = len(cases)
    arr = dict(steps=np.zeros(n, np.int16), robot=np.full((n, T + 1, 7), np.nan), action=np.full((n, T, 2), np.nan),
               reward=np.full((n, T), np.nan), value=np.full((n, T), np.nan), attn_in=np.full((n, T, H), np.nan),
               attn_ent=np.full((n, T), np.nan), visible=np.zeros((n, T), np.int8),
               humans=np.full((n, HF, H, 5), np.nan), human_meta=np.full((n, H, 3), np.nan))
    robot_row = lambda r: [r.px, r.py, r.theta, r.vx, r.vy, r.gx, r.gy]
    human_rows = lambda: [[h.px, h.py, h.vx, h.vy, h.radius] for h in raw.humans]
    rows = []
    try:
        for k, case in enumerate(cases):
            obs, _ = env.reset(options={'phase': 'test', 'test_case': case, 'rule': scene[1]})
            m = len(raw.humans)
            if m != scene[2] or raw.robot.visible:
                raise ValueError('Environment reset violated scene contract')
            fields = ('px', 'py', 'vx', 'vy', 'radius', 'gx', 'gy', 'v_pref', 'theta')
            state = [[float(getattr(a, f)) for f in fields] for a in [raw.robot, *raw.humans]]
            state_hash = hashlib.sha256(json.dumps(state, separators=(',', ':'), allow_nan=False).encode()).hexdigest()
            arr['human_meta'][k, :m] = [[h.gx, h.gy, h.v_pref] for h in raw.humans]
            agent.reset(raw)
            distance, ret, t, hit = 0., 0., 0, None
            while True:
                visible = int(np.count_nonzero(raw.sensor_mask[-1]))
                arr['visible'][k, t] = visible
                arr['robot'][k, t] = robot_row(raw.robot)
                arr['humans'][k, t, :m] = human_rows()
                action, value, attn, ent = agent.act(obs, raw)
                if action.shape != (2,) or not np.isfinite(action).all():
                    raise ValueError('Invalid action')
                action = np.clip(action, env.action_space.low, env.action_space.high)
                arr['action'][k, t], arr['value'][k, t], arr['attn_ent'][k, t] = action, value, ent
                if attn is not None:
                    if visible == m:  # slot mapping needs every human visible; otherwise attn_in stays NaN (see visible)
                        arr['attn_in'][k, t, :m] = attn
                hit = first_collision(arr['robot'][k, t], action, arr['humans'][k, t, :m], raw.time_step)
                # crowd_sim.step checks the time limit before collision: an overlap on the last step is reported as Timeout
                timed_out = raw.global_time >= raw.time_limit - raw.time_step
                prev = np.array([raw.robot.px, raw.robot.py])
                obs, reward, terminated, truncated, info = env.step(action)
                arr['reward'][k, t] = reward
                ret += gamma ** t * reward
                distance += float(np.linalg.norm(np.array([raw.robot.px, raw.robot.py]) - prev))
                t += 1
                if terminated or truncated:
                    break
            flags = {'ReachGoal': info['reachgoal'], 'Collision': info['collision'], 'Timeout': info['timeout']}
            if sum(flags.values()) != 1 or bool(flags['Timeout']) != bool(truncated):
                raise ValueError('Ambiguous termination')
            outcome = next(o for o, v in flags.items() if v)
            if (outcome == 'Collision') != (hit is not None and not timed_out) or (outcome == 'Timeout') != timed_out:
                raise ValueError('Collision replica disagrees with simulator')
            arr['steps'][k], arr['robot'][k, t] = t, robot_row(raw.robot)
            # Robot is invisible, so humans evolve independently of it; continue them exactly as crowd_sim.step.
            for f in range(t, HF):
                arr['humans'][k, f, :m] = human_rows()
                if f + 1 < HF:
                    acts = [h.act([o.get_observable_state() for o in raw.humans if o is not h]) for h in raw.humans]
                    for h, a in zip(raw.humans, acts):
                        h.step(a, raw.time_step)
            rows.append({'scene': name, 'case_id': case, 'outcome': outcome, 'time': float(raw.global_time),
                         'path_length': distance, 'steps': t, 'initial_state_sha256': state_hash,
                         'scene_seed': case + 1000, 'collided_human': None if timed_out else hit,
                         'timeout_overlap_human': hit if timed_out else None, 'return': ret,
                         'policy': agent.label, 'checkpoint_sha256': getattr(agent, 'sha', None)})
    finally:
        env.close()
    with (out / 'cases.jsonl').open('w') as s:
        s.writelines(json.dumps(r, allow_nan=False) + '\n' for r in rows)
    np.savez_compressed(out / 'traj.npz', **arr)
    (out / 'completion.json').write_text(json.dumps({'status': 'COMPLETED', 'cases': [cases[0], cases[-1]], 'sha256': {
        f: sha256(out / f) for f in ('cases.jsonl', 'traj.npz')}}, indent=2) + '\n')
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--policy', required=True)  # bc4|ppo2995|ilqr|orca05|orca10
    p.add_argument('--checkpoint')
    p.add_argument('--expected-sha256')
    p.add_argument('--scene', required=True)
    p.add_argument('--cases', required=True, help='start:stop within 0..500')
    p.add_argument('--output', required=True)
    p.add_argument('--arm', choices=sorted(ARMS), help='fail unless the checkpoint encoder is this pooling/order/repr')
    p.add_argument('--nearest-k', type=int, help='learned policies: encode only the k visible people nearest the robot now')
    a = p.parse_args()
    if a.nearest_k is not None and (a.nearest_k < 1 or a.policy == 'ilqr' or a.policy.startswith('orca')):
        raise ValueError('--nearest-k takes k >= 1 and a learned policy')
    sim = yaml_file(NATIVE / 'configs' / 'sim_benchmark.yaml')
    if a.policy == 'ilqr':
        agent = ILQR()
    elif a.policy.startswith('orca'):
        agent = OrcaRobot({'orca05': 0.5, 'orca10': 1.0}[a.policy], sim['Human'])
    else:
        agent = Learned(a.checkpoint, a.expected_sha256, a.arm, a.nearest_k)
    agent.label = a.policy
    torch.set_num_threads(1)
    start, stop = map(int, a.cases.split(':'))
    if not 0 <= start < stop <= 500:
        raise ValueError('Cases must lie in test 0..499')
    scene = next((s for s in SCENES if s[0] == a.scene), None)
    if scene is None:  # crowd-size family: square_w14_h20's geometry (square_crossing, radius 4, width 14), other head counts
        m = re.fullmatch(r'square_w14_h([1-9][0-9]*)', a.scene)
        if m is None:
            raise ValueError(f'Unknown scene {a.scene}')
        scene = (a.scene, 'square_crossing', int(m[1]), 4, 14)
    global H
    H = max(H, scene[2])  # padded width: 20 as before up to 20 people, else the head count (like h20 at width 20)
    rows = record_scene(agent, a.scene, scene, sim, list(range(start, stop)), Path(a.output))
    print(json.dumps({o: sum(r['outcome'] == o for r in rows) for o in ('ReachGoal', 'Collision', 'Timeout')}))


if __name__ == '__main__':
    main()

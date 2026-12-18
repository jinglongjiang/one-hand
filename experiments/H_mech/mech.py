"""Dilution mechanism measurement on trained checkpoints (no training, read-only source).

A: synthetic controlled states -- one 'danger' person close ahead walking at the robot, plus k irrelevant people
   >= 6 m away (static or walking away). Influence of the danger person = change in action mean / value /
   extractor features when it is removed (same k distractors kept).
B: real states from circle_r4_h5, circle_r4_h10, square_w10_h20 (rollouts of one fixed policy, the same states for
   every model). Influence of the nearest visible person = change when it is deleted from all 4 frames.
All inference goes through varying.encode_varying (the 20-slot masked evaluation path), as six_scenes does.
"""
import argparse, json, sys, time
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import PPO

from crowd_sim.wrappers.obswrapper import PastObsStackingWrapper
from p4.evaluation import SCENES
from p4.prototypes.kinematic_handoff.run import yaml_file, NATIVE
from p4.prototypes.kinematic_handoff.six_scenes import FrozenSceneCrowdSim
from p4.prototypes.kinematic_handoff.varying import VisibleHumanMask, encode_varying
from p4.prototypes.kinematic_handoff.pooling import arm_of

H, NP, DT = 20, 4, 0.25
FRAME = 8 + 5 * H + H
P0 = Path('/home/abc/temp/paper4-transformer/p0')
RUNS = {
    'mother_st_mean': [P0 / f'B/results-full/runs/full-s{s}' for s in range(101, 106)],
    'maxcs_st_max': [P0 / f'G-results/school/runs/full-maxcs-s{s}' for s in range(101, 104)],
    'tsmax': [P0 / f'H5-results/4090/runs/full-tsmax-s{s}' for s in (101, 102, 103)]
             + [P0 / f'E-local/runs/full-tsmax-s{s}' for s in (104, 105)],
    'tsmaxcs': [P0 / f'E-local/runs/full-tsmaxcs-s{s}' for s in range(101, 106)],
    'tssmax': [P0 / f'E-local/runs/full-tssmax-s{s}' for s in (104, 105)],
    'ts_mean': [P0 / f'E-results/school/runs/full-ts-s{s}' for s in range(101, 106)],
}
EXPECT_ARM = {'mother_st_mean': 'mean', 'maxcs_st_max': 'max', 'tsmax': 'tsmax', 'tsmaxcs': 'tsmax', 'tssmax': 'tssmax', 'ts_mean': 'ts'}
KS = (0, 1, 2, 5, 10, 15)
BOUNDS = np.zeros((2, 2))  # action low/high, filled from the env
clip = lambda x: np.clip(x, BOUNDS[0], BOUNDS[1])


def load(run, family):
    ckpt = run / json.loads((run / 'result.json').read_text())['final_checkpoint']
    pol = PPO.load(ckpt, device='cpu').policy
    pol.set_training_mode(False)
    if not pol.share_features_extractor:
        raise ValueError('expected a shared features extractor')
    enc = pol.features_extractor
    if arm_of(enc) != EXPECT_ARM[family]:
        raise ValueError(f'{run}: encoder arm {arm_of(enc)} != {EXPECT_ARM[family]}')
    enc.forward_method = lambda obs: encode_varying(enc, obs, H)
    return pol, ckpt.name


@torch.no_grad()
def evaluate(pol, obs):
    x = torch.as_tensor(obs, dtype=torch.float32)
    feat = pol.extract_features(x)
    lat_pi, lat_vf = pol.mlp_extractor(feat)
    mean = pol.action_net(lat_pi)  # Gaussian mean = deterministic action before env clipping
    value = pol.value_net(lat_vf)[:, 0]
    return feat.numpy(), mean.numpy(), value.numpy()


def frame(robot, people):
    """robot (8,) raw; people list of (5,) raw; packed, padded like crowd_sim (px=py=-100, rest 0)."""
    f = np.zeros(FRAME, np.float32)
    f[:8] = robot
    hum = np.zeros((H, 5), np.float32)
    hum[:, :2] = -100.
    for i, p in enumerate(people):
        hum[i] = p
    f[8:8 + 5 * H] = hum.ravel()
    f[8 + 5 * H:8 + 5 * H + len(people)] = 1.
    return f


def synthetic(n_cfg, seed):
    """Returns obs_with[k] and obs_without[k], each (n_cfg, NP*FRAME), plus geometry info."""
    rng = np.random.default_rng(seed)
    kmax = max(KS)
    with_, without = {k: [] for k in KS}, {k: [] for k in KS}
    for _ in range(n_cfg):
        r0 = np.array([rng.uniform(-0.5, 0.5), rng.uniform(-2.5, -1.5)])
        v, th = rng.uniform(0.3, 0.5), np.pi / 2 + rng.uniform(-0.2, 0.2)
        head = np.array([np.cos(th), np.sin(th)])
        # danger: 1.2-2.0 m ahead (+-35 deg), walking straight at the robot at 0.7-1.0 m/s
        d, b = rng.uniform(1.2, 2.0), th + rng.uniform(-0.6, 0.6)
        dpos = r0 + d * np.array([np.cos(b), np.sin(b)])
        dvel = (r0 - dpos) / np.linalg.norm(r0 - dpos) * rng.uniform(0.7, 1.0)
        # distractors: 6-9 m from the robot, any bearing; half static, half walking away at 0.3-0.8 m/s
        dist = []
        for j in range(kmax):
            a, rr = rng.uniform(-np.pi, np.pi), rng.uniform(6., 9.)
            u = np.array([np.cos(a), np.sin(a)])
            dist.append((r0 + rr * u, (0. if j % 2 == 0 else rng.uniform(0.3, 0.8)) * u))
        for k in KS:
            fw, fo = [], []
            for t in range(NP):  # t = NP-1 is the current frame; constant-velocity history
                back = (NP - 1 - t) * DT
                rp = r0 - v * back * head
                robot = np.array([rp[0], rp[1], th, v, 0., 0., 4., 0.3], np.float32)
                ppl = [np.r_[p - vel * back, vel, 0.3] for p, vel in dist[:k]]
                danger = np.r_[dpos - dvel * back, dvel, 0.3]
                fw.append(frame(robot, [danger] + ppl))
                fo.append(frame(robot, ppl))
            with_[k].append(np.concatenate(fw))
            without[k].append(np.concatenate(fo))
    return {k: np.stack(v) for k, v in with_.items()}, {k: np.stack(v) for k, v in without.items()}


def remove_nearest(obs):
    """Delete the person nearest the robot (last frame) from every frame where that slot is valid."""
    o = obs.reshape(NP, FRAME).copy()
    last = o[-1]
    n = int(last[8 + 5 * H:].sum())
    hum = last[8:8 + 5 * H].reshape(H, 5)[:n]
    j = int(np.argmin(np.hypot(hum[:, 0] - last[0], hum[:, 1] - last[1])))
    dmin = float(np.hypot(hum[j, 0] - last[0], hum[j, 1] - last[1]))
    for t in range(NP):
        m = int(o[t, 8 + 5 * H:].sum())
        if j >= m:
            continue
        hum_t = o[t, 8:8 + 5 * H].reshape(H, 5)
        hum_t[j:m - 1] = hum_t[j + 1:m].copy()
        hum_t[m - 1] = [-100., -100., 0., 0., 0.]
        o[t, 8:8 + 5 * H] = hum_t.ravel()
        o[t, 8 + 5 * H + m - 1] = 0.
    return o.ravel(), n, dmin


def collect_real(pol, scenes, cases, every):
    sim = yaml_file(NATIVE / 'configs' / 'sim_benchmark.yaml')
    out = []
    for scene in [s for s in SCENES if s[0] in scenes]:
        settings = deepcopy(sim)
        settings['Sim'].update(human_range=[scene[2]], max_human_num=H, circle_radius=scene[3], square_width=scene[4])
        env = PastObsStackingWrapper(VisibleHumanMask(FrozenSceneCrowdSim(settings, render_mode='train')), n_past=NP)
        try:
            for case in cases:
                obs, _ = env.reset(options={'phase': 'test', 'test_case': case, 'rule': scene[1]})
                t = 0
                while True:
                    if t >= NP and t % every == 0 and obs.reshape(NP, FRAME)[-1, 8 + 5 * H:].sum() >= 2:
                        out.append((scene[0], obs.copy()))
                    with torch.no_grad():
                        a = pol._predict(torch.as_tensor(obs[None], dtype=torch.float32), deterministic=True).numpy()[0]
                    BOUNDS[:] = env.action_space.low, env.action_space.high
                    obs, _, term, trunc, _ = env.step(np.clip(a, env.action_space.low, env.action_space.high))
                    t += 1
                    if term or trunc:
                        break
        finally:
            env.close()
    return out


def selftest():
    o = np.concatenate([frame(np.array([0, 0, 0, 0, 0, 0, 4, .3], np.float32),
                              [np.r_[5., 0, 0, 0, .3], np.r_[1., 0, 0, 0, .3], np.r_[3., 0, 0, 0, .3]])] * NP)
    r, n, d = remove_nearest(o)
    f = r.reshape(NP, FRAME)[-1]
    assert n == 3 and abs(d - 1) < 1e-6 and f[8 + 5 * H:].sum() == 2
    assert list(f[8:18:5]) == [5., 3.] and f[18] == -100.


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--out', default=str(Path(__file__).parent))
    p.add_argument('--n-cfg', type=int, default=48)
    p.add_argument('--cases', type=int, default=8)
    p.add_argument('--every', type=int, default=4)
    p.add_argument('--families', default=','.join(RUNS))  # mother_st_mean first: B states come from its s101
    p.add_argument('--max-seeds', type=int, default=99)
    a = p.parse_args()
    torch.set_num_threads(1)
    selftest()
    out = Path(a.out)
    t0 = time.time()
    with_, without = synthetic(a.n_cfg, 0)
    states = None
    rowsA, rowsB = [], []
    for fam in a.families.split(','):
        for run in RUNS[fam][:a.max_seeds]:
            pol, ck = load(run, fam)
            if states is None:  # real states come from the first model loaded (mother s101), shared by all
                states = collect_real(pol, ('circle_r4_h5', 'circle_r4_h10', 'square_w10_h20'), range(a.cases), a.every)
                removed = [remove_nearest(s) for _, s in states]
                S_full = np.stack([s for _, s in states]); S_rm = np.stack([r[0] for r in removed])
                print('action bounds', BOUNDS.tolist(), flush=True)
                print(f'collected {len(states)} real states in {time.time() - t0:.0f}s', flush=True)
            with torch.no_grad():  # my action-mean path must equal SB3's deterministic action
                ref = pol._predict(torch.as_tensor(S_full[:16], dtype=torch.float32), deterministic=True).numpy()
                vref = pol.predict_values(torch.as_tensor(S_full[:16], dtype=torch.float32))[:, 0].numpy()
            _, am, vm = evaluate(pol, S_full[:16])
            assert np.allclose(ref, am, atol=1e-5) and np.allclose(vref, vm, atol=1e-5), 'evaluate() mismatch'
            f0w = evaluate(pol, with_[0])[0]
            for k in KS:
                fw, aw, vw = evaluate(pol, with_[k])
                fo, ao, vo = evaluate(pol, without[k])
                rowsA.append(dict(family=fam, run=run.name, ckpt=ck, k=k, n_people=k + 1,
                                  act_infl=float(np.linalg.norm(aw - ao, axis=1).mean()),
                                  act_infl_clip=float(np.linalg.norm(clip(aw) - clip(ao), axis=1).mean()),
                                  val_infl=float(np.abs(vw - vo).mean()),
                                  feat_infl=float((np.linalg.norm(fw - fo, axis=1) / np.linalg.norm(fw, axis=1)).mean()),
                                  feat_shift_vs_k0=float((np.linalg.norm(fw - f0w, axis=1) / np.linalg.norm(f0w, axis=1)).mean()),
                                  act_shift_vs_k0=float(np.linalg.norm(aw - evaluate(pol, with_[0])[1], axis=1).mean())))
            Ff, Af, Vf = evaluate(pol, S_full)
            Fr, Ar, Vr = evaluate(pol, S_rm)
            for i, ((scene, _), (_, n, d)) in enumerate(zip(states, removed)):
                rowsB.append(dict(family=fam, run=run.name, scene=scene, visible=n, nearest_dist=d,
                                  act_infl=float(np.linalg.norm(Af[i] - Ar[i])),
                                  act_infl_clip=float(np.linalg.norm(clip(Af[i]) - clip(Ar[i]))), val_infl=float(abs(Vf[i] - Vr[i])),
                                  feat_infl=float(np.linalg.norm(Ff[i] - Fr[i]) / np.linalg.norm(Ff[i]))))
            print(f'{fam} {run.name} {ck} done {time.time() - t0:.0f}s', flush=True)
    import pandas as pd
    A, B = pd.DataFrame(rowsA), pd.DataFrame(rowsB)
    A.to_csv(out / 'A_per_seed.csv', index=False); B.to_csv(out / 'B_per_state.csv', index=False)
    print(f'total {time.time() - t0:.0f}s')


if __name__ == '__main__':
    main()

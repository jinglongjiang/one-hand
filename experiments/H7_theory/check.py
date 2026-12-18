"""数值检验：聚合层输出"有危险者 - 去掉危险者"的差异范数随人数 N 的变化（tsmaxcs vs 母体 B）。

观测按 encode_varying 的真实路径编码（人工变宽，真实评测 20 槽）。聚合层输出：
- tsmaxcs (order=ts, pooling=max)：pool_people 的输出 (b, d)；
- B (order=st, pooling=mean)：每帧 mean 后、进入位置编码前的 (b, 4, d)，展平为 4d。
同时记录 output_layer 后的特征差异作参考。
"""
import hashlib
import json
import pandas as pd
from p4.evaluation import SCENES
from p4.prototypes.kinematic_handoff.pooling import arm_of
import math
import sys
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import PPO

from p4.prototypes.kinematic_handoff.varying import encode_varying

HERE = Path(__file__).resolve().parent
P0 = Path("/home/abc/temp/paper4-transformer/p0")
MODELS = {
    "tsmaxcs": "E-local/runs/full-tsmaxcs-s{seed}/policy-2995.zip",
    "B": "B/results-full/runs/full-s{seed}/policy-2995.zip",
}
NS = [5, 10, 20, 40]
SAMPLES = 50
DT, N_PAST = 0.25, 4


def scene(rng):
    """一个样本：机器人、危险者、39 个远处无关者（取前 N-1 个），当前时刻状态。"""
    v = rng.uniform(0.2, 0.5)
    robot = dict(p=np.array([0., -4.]), th=math.pi / 2, v=v)
    d, b = rng.uniform(0.8, 1.5), rng.uniform(-0.26, 0.26)  # 正前方 ±15°，0.8–1.5 m
    pd = robot["p"] + d * np.array([math.cos(robot["th"] + b), math.sin(robot["th"] + b)])
    toward = (robot["p"] - pd) / np.linalg.norm(robot["p"] - pd)
    danger = (pd, rng.uniform(0.5, 1.0) * toward)  # 与机器人相向
    far = []
    for _ in range(max(NS) - 1):
        r, a = rng.uniform(6., 10.), rng.uniform(-math.pi, math.pi)
        p = robot["p"] + r * np.array([math.cos(a), math.sin(a)])
        out = a + rng.uniform(-math.pi / 4, math.pi / 4)  # 速度大致背离机器人
        far.append((p, rng.uniform(0., 1.) * np.array([math.cos(out), math.sin(out)])))
    return robot, danger, far


def raw_obs(robot, people):
    """4 帧堆叠，常速度外推历史；帧格式 robot(8) + humans(5N) + mask(N)。"""
    n = len(people)
    frames = []
    for t in range(N_PAST):
        back = (N_PAST - 1 - t) * DT
        heading = np.array([math.cos(robot["th"]), math.sin(robot["th"])])
        rp = robot["p"] - robot["v"] * back * heading
        r = [rp[0], rp[1], robot["th"], robot["v"], 0., 0., 4., 0.3]
        h = [x for p, vel in people for x in (*(p - vel * back), *vel, 0.3)]
        frames += r + h + [1.] * n
    return frames


def aggregate(model, batch):
    """返回 (聚合层输出, output_layer 特征)，都按真实 encode_varying 路径计算。"""
    enc = model.policy.features_extractor
    grabbed = {}
    if getattr(enc, "order", "st") == "ts":
        orig = type(enc).pool_people
        enc.pool_people = lambda s, now: grabbed.setdefault("y", orig(enc, s, now))
        hook = None
    else:
        hook = enc.positional_encoding.register_forward_pre_hook(lambda m, a: grabbed.setdefault("y", a[0].clone()))
    sp = enc.spatial_encoder.register_forward_hook(lambda m, a, o: grabbed.setdefault("z", o.clone()))
    n = (batch.shape[1] // N_PAST - 8) // 6
    with torch.no_grad():
        feat = encode_varying(enc, batch, n)
    sp.remove()
    if hook:
        hook.remove()
    else:
        del enc.pool_people
    z = grabbed["z"].reshape(batch.shape[0], -1, n, grabbed["z"].shape[-1])[:, -1]  # 末帧，每人交互后特征 (b, N, d)
    return grabbed["y"].reshape(batch.shape[0], -1), feat, z


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def observations(robot, humans):
    b, t, n, _ = humans.shape
    x = np.zeros((b, t, 128), np.float32)
    x[:, :, :7], x[:, :, 7] = robot, .3
    slots = x[:, :, 8:108].reshape(b, t, 20, 5)
    slots[:, :, :n] = humans
    slots[:, :, n:, :2] = -100
    x[:, :, 108:108+n] = 1
    assert np.isfinite(x).all()
    return torch.from_numpy(x.reshape(b, -1))


def real_batches(paths, count):
    for sc, _, n, *_ in SCENES:
        initial = None
        for name, (ck, digest) in paths.items():
            d = ck.parent.with_name(ck.parent.name + '-eval') / 'ppo' / sc / '0-500'
            done = json.loads((d/'completion.json').read_text())
            assert done['status'] == 'COMPLETED'
            for file in ('traj.npz','cases.jsonl'):
                assert sha(d/file) == done['sha256'][file]
            rows = [json.loads(x) for x in (d/'cases.jsonl').read_text().splitlines()]
            assert len(rows) == 500 and all(r['case_id'] == i and r['scene'] == sc and
                r['checkpoint_sha256'] == digest for i, r in enumerate(rows))
            ids = [r['initial_state_sha256'] for r in rows]
            assert initial is None or ids == initial
            initial = ids
            with np.load(d/'traj.npz') as z:
                steps = z['steps']
                assert np.array_equal(steps, [r['steps'] for r in rows]) and steps.min() > 0
                i = np.arange(count)
                t = steps[i] // 2
                history = np.maximum(0, t[:, None] + np.arange(-3, 1))
                ix = (i[:, None], history)
                assert (z['visible'][ix] == n).all()
                robot = z['robot'][ix]
                humans = z['humans'][ix][:, :, :n]
                value = z['value'][i, t]
            dist = np.linalg.norm(humans[:, -1, :, :2] - robot[:, -1, None, :2], axis=2)
            k = dist.argmin(1)
            keep = np.arange(n)[None, :] != k[:, None]
            other = humans.transpose(0, 2, 1, 3)[keep].reshape(count, n-1, 4, 5).transpose(0, 2, 1, 3)
            meta = pd.DataFrame(dict(source=name, scene=sc, case=i, step=t, person=k,
                                     distance=dist[i,k], initial_sha256=ids[:count]))
            yield n, meta, observations(robot, humans), observations(robot, other), value, done['sha256']


def measure(model, n, full, removed, k, values=None):
    i = torch.arange(len(k))
    y1, f1, z1 = aggregate(model, full)
    y0, f0, z0 = aggregate(model, removed)
    if values is not None:
        with torch.no_grad():
            v = model.policy.value_net(model.policy.mlp_extractor.forward_critic(f1))
        np.testing.assert_allclose(v.flatten().numpy(), values, atol=1e-5, rtol=1e-5)
    z1, z0 = z1[:, :n], z0[:, :n-1]
    shift = z1[torch.arange(n)[None, :] != k[:, None]].reshape_as(z0) - z0
    own = (z1[i, k] - z0.mean(1)) / n
    broadcast = ((n - 1) / n) * shift.mean(1)
    if arm_of(model.policy.features_extractor) == 'mean':
        torch.testing.assert_close((y1-y0).reshape(len(i),4,-1)[:, -1], own+broadcast, atol=1e-5, rtol=1e-5)
    else:
        torch.testing.assert_close(y1, z1.amax(dim=1))
        torch.testing.assert_close(y0, z0.amax(dim=1))
    return pd.DataFrame(dict(agg_diff=(y1-y0).norm(dim=1), feat_diff=(f1-f0).norm(dim=1),
        agg_norm_without=y0.norm(dim=1), irrelevant_shift=shift.norm(dim=-1).mean(1),
        irrelevant_norm=z0.norm(dim=-1).mean(1), lastframe_mean_own_term=own.norm(dim=1),
        lastframe_mean_broadcast_term=broadcast.norm(dim=1),
        danger_wins_max_channel_frac=(z1.argmax(dim=1) == k[:, None]).float().mean(1)))


def main(smoke=False, csv_sha=None):
    torch.set_num_threads(1)
    rng = np.random.default_rng(20261217)
    scenes = [scene(rng) for _ in range(SAMPLES)]
    seeds = [101] if smoke else range(101, 106)
    paths = {}
    for seed in seeds:
        paths[seed] = {}
        for name, template in MODELS.items():
            ck = P0 / template.format(seed=seed)
            r = json.loads((ck.parent/'result.json').read_text())
            assert r['status']=='COMPLETED' and r['seed']==seed and r['final_checkpoint']==ck.name
            digest = sha(ck)
            assert digest == r['curve'][-1]['checkpoint_sha256']
            paths[seed][name] = ck, digest
    real = list(real_batches(paths[101], 4 if smoke else 500))
    assert len(real)==12
    results = []
    out = dict(seed=20261217, synthetic_samples=SAMPLES, models={}, sources={},
               script_sha256=sha(Path(__file__)))
    csv = HERE/'check.csv'
    if csv_sha:
        assert not smoke and sha(csv)==csv_sha
        raw = pd.read_csv(csv)
    for _, meta, _, _, _, hashes in real:
        src, sc = meta.source.iloc[0], meta.scene.iloc[0]
        out['sources'][src+'/'+sc] = hashes
        if csv_sha:
            part = raw[(raw.source==src) & (raw.scene==sc)]
            assert len(part)==5000
            pd.testing.assert_frame_equal(part[meta.columns].drop_duplicates().reset_index(drop=True),
                                          meta, check_dtype=False)
    for seed in seeds:
        for name, (ck, digest) in paths[seed].items():
            key = f'{name}-s{seed}'
            out['models'][key] = dict(checkpoint=str(ck), sha256=digest)
            if csv_sha:
                continue
            model = PPO.load(str(ck), device='cpu')
            model.policy.set_training_mode(False)
            enc = model.policy.features_extractor
            assert arm_of(enc) == ('tsmax' if name == 'tsmaxcs' else 'mean')
            for n in NS:
                a = torch.tensor([raw_obs(r,[h]+far[:n-1]) for r,h,far in scenes], dtype=torch.float32)
                b = torch.tensor([raw_obs(r,far[:n-1]) for r,h,far in scenes], dtype=torch.float32)
                data = measure(model,n,a,b,torch.zeros(SAMPLES,dtype=torch.long))
                results.append(data.assign(dataset='synthetic', model=name, seed=seed, N=n,
                                           source='synthetic', scene='synthetic', case=np.arange(SAMPLES)))
            for n, meta, a, b, v, hashes in real:
                src = meta.source.iloc[0]
                batches = []
                for start in range(0, len(meta), 100):
                    ix = slice(start,start+100)
                    k = torch.from_numpy(meta.person.values[ix])
                    batches.append(measure(model,n,a[ix],b[ix],k,v[ix] if seed==101 and src==name else None))
                data = pd.concat(batches,ignore_index=True)
                results.append(meta.join(data).assign(dataset='real',model=name,seed=seed,N=n))
            print(key, 'checked', flush=True)
    if not csv_sha:
        raw = pd.concat(results, ignore_index=True)
    keys = ['dataset','model','seed','N']
    metrics = list(raw.loc[:,'agg_diff':'danger_wins_max_channel_frac'].columns)
    assert len(raw)==(496 if smoke else 62000)
    assert set(raw.seed)==set(seeds) and set(raw.model)==set(MODELS)
    assert raw.groupby(['source','scene','case','N']).size().eq(2*len(seeds)).all()
    assert np.isfinite(raw[metrics]).all().all()
    assert not raw.duplicated(keys+['source','scene','case']).any()
    per = raw.groupby(keys+['scene','source'])[metrics].mean()
    means = per.groupby(keys).mean()
    out['by_source_scene'] = per.reset_index().to_dict('records')
    out['by_seed'] = means.reset_index().to_dict('records')
    ratios = []
    for (ds, name, seed), group in means.groupby(level=[0,1,2]):
        g = group.droplevel([0,1,2])
        for m in ['agg_diff','feat_diff']:
            ratios.append(dict(dataset=ds, model=name, seed=int(seed), metric=m,
                slope=float(np.polyfit(np.log(g.index),np.log(g[m]),1)[0]), retention=float(g.loc[20,m]/g.loc[5,m])))
    out['ratios'] = ratios
    payload = json.dumps(out, indent=2, allow_nan=False)
    assert len(json.loads(payload)['ratios'])==8*len(seeds)
    if smoke:
        plot(means, smoke=True)
        print('smoke OK', len(raw))
        return
    if not csv_sha:
        raw.to_csv(csv, index=False)
    (HERE/'check.json').write_text(payload+'\n')
    plot(means)


def plot(means, smoke=False):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from audit_panel_alignment import require_matplotlib_panel_alignment
    plt.rcParams.update({'font.size':9, 'pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False})
    fig, axes = plt.subplots(2, 2, figsize=(8, 5.8), layout='constrained', sharey=True)
    for row, (ds, label) in enumerate([('synthetic','Controlled'), ('real','Recorded')]):
        for col, (m, title) in enumerate([('agg_diff','Pooling'), ('feat_diff','Output feature')]):
            ax = axes[row,col]
            for name, color, marker in [('tsmaxcs','#ad4926','o'), ('B','#21669a','s')]:
                x = means.loc[(ds,name),m].unstack('N')
                x = x.div(x[5],axis=0)
                ax.errorbar(x.columns,x.mean(),yerr=None if smoke else x.std(),fmt=marker+'-',capsize=3,
                            color=color,label=name,ms=4,linewidth=1.5)
            ax.set_xticks(x.columns)
            ax.set_title(f'{label} · {title}')
            ax.grid(axis='y',alpha=.25)
            if col==0: ax.set_ylabel('Signal relative to N = 5')
            if row==1: ax.set_xlabel('People (N)')
    fig.legend(*axes[0,0].get_legend_handles_labels(), loc='outside lower center',
               ncol=2,frameon=False,title='Mean ± SD across five training seeds')
    axes[0,0].set_ylim(bottom=0)
    require_matplotlib_panel_alignment(fig,json_out=None if smoke else HERE/'alignment.json')
    if not smoke:
        fig.savefig(HERE/'check.png',dpi=300)
    plt.close(fig)


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument('--smoke', action='store_true')
    mode.add_argument('--from-csv', metavar='SHA256')
    args = parser.parse_args()
    main(args.smoke, args.from_csv)

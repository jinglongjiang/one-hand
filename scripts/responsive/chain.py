"""Serial evaluation and paired reports for the frozen R1/R2 contract."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import traceback

import numpy as np

P = Path('/home/abc/temp/paper4-transformer/p0')
ROOT = P / 'H7/responsive'
ATTR = P / 'H7/attribution'
SCENES = ['circle_r4_h5', 'square_w10_h10', 'circle_r4_h10', 'square_w10_h20', 'circle_r6_h12', 'square_w14_h20']
ARMS = ['tsmaxcs', 'B', 'mixed', 'sarl', 'dsrnn', 'pss', 'orca']
SEEDS = list(range(101, 106))
PYTHON = P / 'D/venv-sb3/bin/python'
EVAL = ROOT / 'src/scripts/responsive/evaluate.py'


def paths(arm, seed, scene):
    if arm == 'tsmaxcs':
        src, run, result = P/'H7/sat6000/src', P/f'E-local/runs/full-tsmaxcs-s{seed}', P/f'E-local/runs/full-tsmaxcs-s{seed}-eval'
    elif arm == 'B':
        src, run, result = P/'B/results-full/src-6e74db1', P/f'B/results-full/runs/full-s{seed}', P/f'B/results-full/runs/full-s{seed}-eval'
    elif arm == 'mixed':
        src, run, result = P/'H6/opponents-mixed-src', None, P/f'H6/auto-chain/results/mixed-s{seed}-eval'
    elif arm == 'sarl':
        src, run, result = P/'H6/opponents3-src', P/f'H6/opponents3-runs/sarl-s{seed}', P/f'H6/auto-chain/results/sarl-s{seed}-eval'
    elif arm == 'dsrnn':
        src, run, result = P/'H6/opponents3-dsrnnport-src', P/f'H6/opponents3-runs-dsrnnport/dsrnnport-s{seed}', P/f'H6/auto-chain/results/dsrnnport-s{seed}-eval'
    elif arm == 'pss':
        src, run, result = P/'H6/opponents3-pssfix-src', P/f'H6/opponents3-runs-pssfix/pss-s{seed}', P/f'H6/auto-chain/results/pssfix-s{seed}-eval'
    else:
        src, run, result = P/'H7/sat6000/src', None, P/'H7/nonlearn/results/orca'
    ck = (run / json.loads((run/'result.json').read_text())['final_checkpoint']) if run else (ROOT/f'checkpoints/mixed-s{seed}.zip' if arm == 'mixed' else None)
    return src, ck, result/'ppo'/scene/'0-500'


def original(arm, seed, scene):
    from evaluate import attribution
    from p4.prototypes.kinematic_handoff import traj_record as rec
    dt = rec.yaml_file(rec.NATIVE/'configs'/'sim_benchmark.yaml')['Sim']['time_step']
    assert dt == .25
    _, _, path = paths(arm, seed, scene)
    completion = json.loads((path/'completion.json').read_text())
    import hashlib
    for name in ('cases.jsonl', 'traj.npz'):
        digest = hashlib.sha256((path/name).read_bytes()).hexdigest()
        assert digest == completion['sha256'][name], (path, name)
    rows = [json.loads(s) for s in (path/'cases.jsonl').read_text().splitlines()]
    assert len(rows) == 500 and [r['case_id'] for r in rows] == list(range(500))
    with np.load(path/'traj.npz') as z:
        steps, robot, humans = z['steps'], z['robot'], z['humans']
        for i, row in enumerate(rows):
            if row['outcome'] == 'Collision':
                end = int(steps[i]); assert end == row['steps'] and end > 0
                start = max(0, end - int(np.ceil(.5 / dt)))
                window = [(robot[i, j], humans[i, j, :int(scene.split('h')[-1])]) for j in range(start, end)]
                row['attribution'] = attribution(window, dt)
            else:
                row['attribution'] = None
    return rows


def stats(data, metric, n=10000):
    # shape scene x seed x case; shared case and seed draws across methods
    rng = np.random.default_rng(20261216)
    si = rng.integers(0, 5, (n, 5))
    ci = rng.integers(0, 500, (6, n, 500))
    out = {}
    for arm in ARMS[1:]:
        d = data['tsmaxcs'] - data[arm]
        boot = np.empty((n, 6))
        for j in range(0, n, 100):
            boot[j:j+100] = np.stack([d[k][si[j:j+100, :, None], ci[k, j:j+100, None, :]].mean((1,2)) for k in range(6)], axis=1)
        out[arm] = {}
        for k, label in enumerate(SCENES + ['extrapolation']):
            sample = boot[:, k] if k < 6 else boot[:, 1:].mean(axis=1)
            point = d[k].mean() if k < 6 else d[1:].mean()
            out[arm][label] = {'difference_pp': float(point*100), 'ci95_pp': (np.percentile(sample, [2.5,97.5])*100).tolist()}
    return out


def report(responsive, originals):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    for protocol, data in [('invisible', originals), ('responsive', responsive)]:
        for arm in ARMS:
            for k in range(6):
                for seed in range(5):
                    assert all(x['initial_state_sha256'] == y['initial_state_sha256'] for x,y in zip(data[arm][k][seed], originals['B'][k][seed]))
    indicators = {}
    for protocol, data in [('invisible', originals), ('responsive', responsive)]:
        indicators[protocol] = {metric: {arm: np.array([[[int(r['outcome'] == 'ReachGoal') if metric == 'success' else int(r['attribution'] == metric) for r in rows] for rows in scenes] for scenes in data[arm]], dtype=np.float32) for arm in ARMS} for metric in ('success', 'robot', 'human', 'undetermined')}
    rsp = indicators['responsive']['success']
    ci = stats(rsp, 'success')
    verdict = {'criterion': 'all extrapolation success paired bootstrap lower 95% CI > 0', 'comparisons': ci, 'status': 'SUPPORTED' if all(ci[a]['extrapolation']['ci95_pp'][0] > 0 for a in ARMS[1:6]) else 'REFUTED', 'bootstrap': {'n':10000, 'seed':20261216}}
    (ROOT/'verdict.json').write_text(json.dumps(verdict, indent=2, ensure_ascii=False)+'\n')
    lines = ['# R1: robot visible', '', '| Method | Scene | Success % | Collision % | Timeout % |', '|---|---|---:|---:|---:|']
    for arm in ARMS:
        for k,scene in enumerate(SCENES + ['extrapolation']):
            groups = responsive[arm][k:k+1] if k < 6 else responsive[arm][1:]
            rows = [r for group in groups for seed in group for r in seed]
            lines.append('| %s | %s | %s |' % (arm,scene,' | '.join('%.2f' % (100*sum(r['outcome']==o for r in rows)/len(rows)) for o in ('ReachGoal','Collision','Timeout'))))
    lines += ['', '## Paired bootstrap: tsmaxcs minus opponents, extrapolation, percentage points', '', '| Opponent | Difference | 95% CI |', '|---|---:|---:|']
    for arm,scenes in ci.items():
        v = scenes['extrapolation']
        lines.append('| %s | %.2f | [%.2f, %.2f] |' % (arm,v['difference_pp'],*v['ci95_pp']))
    (ROOT/'summary.md').write_text('\n'.join(lines)+'\n')
    fig, ax = plt.subplots(figsize=(14,6)); x = np.arange(6); width=.11
    for i,arm in enumerate(ARMS): ax.bar(x+(i-3)*width, rsp[arm].mean(axis=(1,2))*100, width, label=arm)
    ax.set_xticks(x, SCENES, rotation=25, ha='right'); ax.set_ylabel('Success (%)'); ax.legend(ncol=4); fig.tight_layout(); fig.savefig(ROOT/'success.png', dpi=180); plt.close(fig)
    ATTR.mkdir(parents=True, exist_ok=True)
    tables = ['# R2: collision attribution', '', 'Percent of all episodes; extrapolation is the macro average of five scenes. ORCA is deterministic and its one run is repeated for seed summaries.', '', '| Protocol | Method | Scene | Robot % | Human % | Undetermined % |', '|---|---|---|---:|---:|---:|']
    all_ci = {}
    for protocol in ('invisible','responsive'):
        for arm in ARMS:
            values = [indicators[protocol][m][arm].mean(axis=(1,2))*100 for m in ('robot','human','undetermined')]
            for k,label in enumerate(SCENES+['extrapolation']):
                v = [a[k] if k<6 else a[1:].mean() for a in values]
                tables.append('| %s | %s | %s | %.2f | %.2f | %.2f |' % (protocol,arm,label,*v))
        all_ci[protocol] = {metric: stats(indicators[protocol][metric], metric) for metric in ('robot','human','undetermined')}
    tables += ['', '## Paired bootstrap: tsmaxcs minus opponents, percentage points', '', '| Protocol | Metric | Opponent | Scene | Difference | 95% CI |', '|---|---|---|---|---:|---:|']
    for protocol in all_ci:
        for metric, comps in all_ci[protocol].items():
            for arm,scenes in comps.items():
                for scene,v in scenes.items():
                    tables.append('| %s | %s | %s | %s | %.2f | [%.2f, %.2f] |' % (protocol,metric,arm,scene,v['difference_pp'],*v['ci95_pp']))
    (ATTR/'summary.md').write_text('\n'.join(tables)+'\n')
    (ATTR/'verdict.json').write_text(json.dumps({'status':'COMPLETED','bootstrap':{'n':10000,'seed':20261216},'comparisons':all_ci}, indent=2)+'\n')


def main():
    assert json.loads((ROOT/'preflight.json').read_text())['scene_seed_datasets'] == 186
    assert (ROOT/'smoke-attribution.json').is_file(), 'smoke attribution comparison incomplete'
    assert all((ROOT/f'smoke-{a}.json').is_file() for a in ARMS), 'smoke incomplete'
    for a in ARMS:
        assert len(json.loads((ROOT/f'smoke-{a}.json').read_text())) == 20
    old = {}
    for arm in ARMS:
        old[arm] = []
        for scene in SCENES:
            previous = [original(arm, seed, scene) for seed in (SEEDS if arm != 'orca' else [101])]
            if arm == 'orca': previous *= 5
            old[arm].append(previous)
            print('original validated', arm, scene, flush=True)
    for arm in ARMS:
        for k in range(6):
            for seed in range(5):
                assert all(x['initial_state_sha256'] == y['initial_state_sha256'] for x,y in zip(old[arm][k][seed], old['B'][k][seed]))
    last_start = 0.
    for arm in ARMS:
        for seed in (SEEDS if arm != 'orca' else [101]):
            for scene in SCENES:
                src, ck, base = paths(arm, seed, scene)
                out = ROOT/'results'/f'{arm}-s{seed}'/f'{scene}.json'
                assert not out.exists(), out
                while True:
                    load = float(Path('/proc/loadavg').read_text().split()[0])
                    mem = int(next(x.split()[1] for x in Path('/proc/meminfo').read_text().splitlines() if x.startswith('MemAvailable:')))
                    wait = max(0., 15 - (time.monotonic() - last_start))
                    gpu = int(subprocess.check_output(['nvidia-smi', '--query-gpu=memory.used', '--format=csv,noheader,nounits'], text=True).strip())
                    if load <= 12 and mem >= 6291456 and gpu <= 9728 and not wait: break
                    time.sleep(max(15, wait))
                env = dict(os.environ, PYTHONPATH=f'{src}:{src}/third_party/KinematicRL', OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1', CUDA_VISIBLE_DEVICES='')
                args = ['nice','-n','19',str(PYTHON),str(EVAL),'--arm',arm,'--scene',scene,'--baseline',str(base/'cases.jsonl'),'--output',str(out),'--count','500']
                if ck: args += ['--checkpoint',str(ck)]
                last_start = time.monotonic()
                completed = subprocess.run(args, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
                print(completed.stdout, flush=True)
                if completed.returncode:
                    raise RuntimeError('evaluation failed: ' + completed.stdout[-4000:])
    data = {}
    for arm in ARMS:
        data[arm] = []
        for scene in SCENES:
            current = []
            for seed in (SEEDS if arm != 'orca' else [101]):
                current.append(json.loads((ROOT/'results'/f'{arm}-s{seed}'/f'{scene}.json').read_text()))
            if arm == 'orca': current *= 5
            data[arm].append(current)
    report(data, old)


if __name__ == '__main__':
    try:
        main()
    except BaseException:
        error = traceback.format_exc()
        (ROOT/'DONE.json').write_text(json.dumps({'status':'FAILED','error':error[-4000:]}, indent=2)+'\n')
        raise
    else:
        (ROOT/'DONE.json').write_text(json.dumps({'status':'COMPLETED'}, indent=2)+'\n')

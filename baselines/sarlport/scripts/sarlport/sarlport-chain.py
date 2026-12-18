#!/usr/bin/env python3
"""SARL-gmax pre-registered smoke, then five seeds and paired evaluation."""
import collections
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import re
import signal
import socket
import subprocess
import sys
import time
import traceback

H6 = Path('/home/abc/temp/paper4-transformer/p0/H6')
A = H6 / 'auto-chain'
SRC = H6 / 'opponents3-sarlport-src'
PYTHON = '/home/abc/temp/paper4-transformer/p0/D/venv-sb3/bin/python'
COMMIT = os.environ.get('SARLPORT_COMMIT')
SMOKE = H6 / 'sarlport-smoke' / 'sarl_gmax-s101'
VERDICT = A / 'sarlport-smoke-verdict.json'
DONE = A / 'sarlport-DONE.json'
SCENES = ['circle_r4_h5', 'square_w10_h10', 'circle_r4_h10', 'square_w10_h20', 'circle_r6_h12', 'square_w14_h20']
ENV = dict(os.environ, PYTHONPATH=str(SRC / 'third_party/KinematicRL') + ':' + str(SRC),
           CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1',
           NPY_DISABLE_CPU_FEATURES='AVX512F AVX512CD AVX512_SKX AVX512_CLX AVX512_CNL AVX512_ICL',
           OPENBLAS_CORETYPE='Haswell', ATEN_CPU_CAPABILITY='avx2', MKL_ENABLE_INSTRUCTIONS='AVX2')
last_start = 0.0


def atomic(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2) + '\n')
    os.replace(str(tmp), str(path))


def identity(pid):
    return Path('/proc/%d/stat' % pid).read_text().rsplit(')', 1)[1].split()[19]


def ready():
    mem = {x.split()[0].rstrip(':'): int(x.split()[1]) for x in Path('/proc/meminfo').read_text().splitlines() if len(x.split()) >= 2}
    return os.getloadavg()[0] <= 12 and mem['MemAvailable'] >= 6 * 1024 * 1024


def launch(args, log, ident):
    global last_start
    while time.monotonic() - last_start < 15 or not ready():
        time.sleep(5)
    log.parent.mkdir(parents=True, exist_ok=True)
    with log.open('xb') as f:
        p = subprocess.Popen(args, cwd=str(SRC), env=ENV, stdin=subprocess.DEVNULL, stdout=f, stderr=subprocess.STDOUT)
    start = identity(p.pid)
    atomic(ident, {'pid': p.pid, 'starttime': start, 'argv': args})
    last_start = time.monotonic()
    print('started', p.pid, start, str(log), flush=True)
    return p, start


def train_args(seed, output, smoke):
    return [PYTHON, '-u', '-m', 'p4.prototypes.kinematic_handoff.independent', '--config',
            'configs/p0-b-independent-port-smoke.yaml' if smoke else 'configs/p0-b-independent.yaml',
            '--output', str(output), '--seed', str(seed), '--machine', socket.gethostname(),
            '--pooling', 'sarl_gmax', '--start', 'converge']


def rates(rows):
    assert rows and all(r['outcome'] in ('success', 'collision', 'timeout') for r in rows)
    c = collections.Counter(r['outcome'] for r in rows)
    return {'success': 100 * c['success'] / len(rows), 'collision': 100 * c['collision'] / len(rows),
            'timeout': 100 * c['timeout'] / len(rows), 'cases': len(rows)}


def decide(il, ppo, training_ok, evaluation_ok):
    criteria = {'exit_and_evaluation_normal': bool(training_ok and evaluation_ok),
                'il_ep0_at_least_61': il is not None and il['success'] >= 61,
                'ppo_at_least_il_minus_10': il is not None and ppo is not None and ppo['success'] >= il['success'] - 10}
    return {'pass': all(criteria.values()), 'il_ep0': il, 'ppo_approx_300': ppo, 'criteria': criteria}


def worker_dev(checkpoint, output, count, expected):
    import torch
    from stable_baselines3 import PPO
    from p4.prototypes.kinematic_handoff.diagnostic import NATIVE
    from p4.prototypes.kinematic_handoff.run import yaml_file
    from p4.prototypes.kinematic_handoff.validation import evaluate_cases
    torch.set_num_threads(1)
    model = PPO.load(str(checkpoint), device='cpu')
    assert model.policy.features_extractor.pooling == expected
    rows = evaluate_cases(model, yaml_file(NATIVE / 'configs/sim_benchmark.yaml'), range(500, 500 + count))
    assert [r['native_case_id'] for r in rows] == list(range(500, 500 + count))
    atomic(output, {'rates': rates(rows), 'rows': rows, 'checkpoint_sha256': hashlib.sha256(Path(checkpoint).read_bytes()).hexdigest()})


def worker_scene(checkpoint, output, scene_name, count, expected):
    import torch
    spec = importlib.util.spec_from_file_location('eval_opponent', str(A / 'eval-opponent.py'))
    eo = importlib.util.module_from_spec(spec); spec.loader.exec_module(eo)
    torch.set_num_threads(1)
    scene = next(s for s in eo.SCENES if s[0] == scene_name)
    agent = eo.Agent(str(checkpoint), expected)
    sim = eo.rec.yaml_file(eo.rec.NATIVE / 'configs/sim_benchmark.yaml')
    rows = eo.rec.record_scene(agent, scene_name, scene, sim, list(range(count)), Path(output))
    assert len(rows) == count and [r['case_id'] for r in rows] == list(range(count))


def report():
    spec = importlib.util.spec_from_file_location('report_dsrnnport', str(A / 'report-dsrnnport.py'))
    module = importlib.util.module_from_spec(spec); spec.loader.exec_module(module)
    module.OUT = H6.parent / 'H' / 'second-base-sarl.md'
    module.SUMMARY = A / 'sarlport-summary.json'
    module.run = lambda arm, seed: A / 'results' / (('sarl-s%d-eval' if arm == 'dsrnn' else 'sarlport-s%d-eval') % seed)
    module.main()
    text = module.OUT.read_text()
    lines = text.splitlines()
    lines[0] = '# 第二底座：SARL-gmax + cs'
    lines[2] = '预登记见 H/paper4-q1-plan.md「必补 3」。移植臂为 SARL 独立 sigmoid 门控逐通道最大池化 + converge 开局；对照为现有 SARL s101–105。六场×500，同种子同场景逐局核对初始状态哈希。'
    text = '\n'.join(lines).replace('DS-RNN+attnmax+cs', 'SARL-gmax+cs').replace('DS-RNN', 'SARL') + '\n'
    module.OUT.write_text(text)
    summary = json.loads(module.SUMMARY.read_text().replace('DS-RNN+attnmax+cs', 'SARL-gmax+cs').replace('DS-RNN', 'SARL').replace('port-dsrnn', 'port-sarl'))
    atomic(module.SUMMARY, summary)
    return summary


def run_smoke():
    log = A / 'sarlport-smoke-train.log'
    p, start = launch(train_args(101, SMOKE, True), log, A / 'sarlport-smoke-train.pid')
    checkpoint = None
    while p.poll() is None:
        text = log.read_text(errors='replace')
        found = re.findall(r'Saved (policy-0(?:29[5-9]|300)\.zip) at (\d+) completed PPO episodes', text)
        if found:
            checkpoint = SMOKE / found[-1][0]
            if checkpoint.is_file():
                assert identity(p.pid) == start and p.poll() is None
                os.kill(p.pid, signal.SIGTERM)
                break
        time.sleep(2)
    rc = p.wait()
    training_ok = checkpoint is not None and rc in (-signal.SIGTERM, 0)
    print('smoke training exit', rc, 'controlled', training_ok, 'checkpoint', checkpoint, flush=True)
    il = ppo = None
    eval_ok = False
    error = None
    try:
        if not training_ok:
            raise RuntimeError('smoke training did not reach the saved checkpoint')
        for name, ck in [('il', SMOKE / 'policy-0000.zip'), ('ppo', checkpoint)]:
            dest = A / ('sarlport-smoke-' + name + '.json')
            q, _ = launch([PYTHON, str(Path(__file__).resolve()), '--dev', str(ck), str(dest), '100', 'sarl_gmax'],
                          A / ('sarlport-smoke-' + name + '.log'), A / ('sarlport-smoke-' + name + '.pid'))
            if q.wait() != 0: raise RuntimeError(name + ' evaluation failed')
        ild = json.loads((A / 'sarlport-smoke-il.json').read_text())
        ppod = json.loads((A / 'sarlport-smoke-ppo.json').read_text())
        assert [r['initial_state_sha256'] for r in ild['rows']] == [r['initial_state_sha256'] for r in ppod['rows']]
        base = json.loads((H6 / 'opponents3-runs/sarl-s101/cases.json').read_text())
        base = sorted((r for r in base if r['scheduled_episodes'] == 0 and r['case_id'] < 100), key=lambda r: r['case_id'])
        assert len(base) == 100 and rates(base)['success'] == 71
        assert [r['initial_state_sha256'] for r in base] == [r['initial_state_sha256'] for r in ild['rows']]
        il, ppo, eval_ok = ild['rates'], ppod['rates'], True
    except Exception as e:
        error = repr(e)
    result = decide(il, ppo, training_ok, eval_ok)
    result.update(training_exit=rc, controlled_stop=training_ok, checkpoint=str(checkpoint), error=error,
                  baseline_sarl_il_ep0=71, criterion_note='controlled SIGTERM after complete checkpoint is the authorized normal stop')
    atomic(VERDICT, result)
    return result


def formal():
    running = []
    for seed in range(101, 106):
        stem = 'sarlport-s%d' % seed
        output = H6 / 'opponents3-runs-sarlport' / stem
        p, start = launch(train_args(seed, output, False), A / (stem + '-train.log'), A / (stem + '-train.pid'))
        running.append((seed, output, p, start))
    failures = [(seed, p.wait()) for seed, _, p, _ in running]
    if any(code for _, code in failures):
        raise RuntimeError('formal training exits: %r' % failures)
    for seed, output, p, start in running:
        result = json.loads((output / 'result.json').read_text())
        assert result['status'] == 'COMPLETED' and result['pooling'] == 'sarl_gmax' and result['start'] == 'converge'
        assert result['seed'] == seed and result['ppo_episodes'] >= 2995
        checkpoint = output / result['final_checkpoint']
        assert checkpoint.is_file() and checkpoint.parent == output
        for scene in SCENES:
            stem = 'sarlport-s%d-%s' % (seed, scene)
            dest = A / 'results' / ('sarlport-s%d-eval' % seed) / 'ppo' / scene / '0-500'
            q, _ = launch([PYTHON, str(Path(__file__).resolve()), '--scene', str(checkpoint), str(dest), scene, '500', 'sarl_gmax'],
                          A / 'evaljobs' / (stem + '.log'), A / 'evaljobs' / (stem + '.pid'))
            if q.wait(): raise RuntimeError('evaluation failed: ' + stem)
        sys.path.insert(0, str(A))
        from controller import validate_cases
        validate_cases(A / 'results' / ('sarlport-s%d-eval' % seed))
    return report()


def main():
    if sys.argv[1:2] == ['--dev']:
        worker_dev(Path(sys.argv[2]), Path(sys.argv[3]), int(sys.argv[4]), sys.argv[5]); return
    if sys.argv[1:2] == ['--scene']:
        worker_scene(Path(sys.argv[2]), Path(sys.argv[3]), sys.argv[4], int(sys.argv[5]), sys.argv[6]); return
    if sys.argv[1:2] == ['--self-test']:
        x = {'success': 61}; y = {'success': 51}
        assert decide(x, y, True, True)['pass']
        assert not decide(x, {'success': 50}, True, True)['pass']
        assert not decide(x, y, False, True)['pass']
        assert identity(os.getpid()).isdigit()
        print('self-test passed'); return
    print('chain starting', os.getpid(), identity(os.getpid()), flush=True)
    if os.environ.get('SARLPORT_READY_FIFO'):
        with open(os.environ['SARLPORT_READY_FIFO'], 'w') as stream:
            stream.write('ready\n')
    prereg = A / 'sarlport-preregistration.json'
    for p in (VERDICT, DONE, SMOKE, prereg, A / 'sarlport-smoke-train.log'):
        if p.exists(): raise RuntimeError('refusing to overwrite ' + str(p))
    commit = subprocess.check_output(['git', '-C', str(SRC), 'rev-parse', 'HEAD'], text=True).strip()
    assert COMMIT and commit == COMMIT
    assert not subprocess.check_output(['git', '-C', str(SRC), 'status', '--porcelain'], text=True).strip()
    files = [H6.parent / 'H/paper4-q1-plan.md', A / 'report-dsrnnport.py', Path(__file__).resolve(),
             SRC / 'configs/p0-b-independent-port-smoke.yaml', SRC / 'configs/p0-b-independent.yaml',
             H6 / 'opponents3-runs/sarl-s101/cases.json']
    for seed in range(101, 106):
        for scene in SCENES:
            matches = list((A / 'results' / ('sarl-s%d-eval' % seed) / 'ppo' / scene).glob('*/cases.jsonl'))
            assert len(matches) == 1, (seed, scene, matches)
            files.extend(matches)
    atomic(prereg, {'commit': commit, 'sha256': {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in files},
                    'smoke_il_threshold': 61, 'smoke_ppo_margin': 10, 'bootstrap_seed': 20261216,
                    'bootstrap_samples': 10000})
    try:
        result = run_smoke()
    except Exception as e:
        result = decide(None, None, False, False); result['error'] = repr(e)
        atomic(VERDICT, result)
        print(traceback.format_exc(), flush=True)
    print('smoke verdict', json.dumps(result, ensure_ascii=False), flush=True)
    if not result['pass']: return
    try:
        summary = formal()
        atomic(DONE, {'status': 'COMPLETED', 'commit': commit, 'smoke': str(VERDICT), 'summary': summary,
                      'report': str(H6.parent / 'H/second-base-sarl.md')})
    except Exception as e:
        atomic(DONE, {'status': 'FAILED', 'commit': commit, 'error': repr(e), 'traceback': traceback.format_exc()})
        raise


if __name__ == '__main__': main()

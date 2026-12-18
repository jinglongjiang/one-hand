"""Launch the preregistered tsmaxcs saturation comparison."""
import concurrent.futures
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess
import time
import traceback

BASE = Path('/home/abc/temp/paper4-transformer/p0/H7/sat6000')
SRC = BASE/'src'
OLD = Path('/home/abc/temp/paper4-transformer/p0/E-local/runs')
PREV = Path('/home/abc/temp/paper4-transformer/p0/H6/futtok-smoke/eval')
PYTHON = '/home/abc/temp/paper4-transformer/p0/D/venv-sb3/bin/python'
REMOTE = '/home/jasper/temp/paper4/sat6000'
REMOTE_PY = '/home/jasper/temp/paper4/futtok-r3/venv/bin/python'
SCENES = ('circle_r4_h5','square_w10_h10','circle_r4_h10','square_w10_h20','circle_r6_h12','square_w14_h20')
METRICS = ('success','collision','timeout')


def save(path, data):
    path = Path(path)
    tmp = path.with_name(path.name + '.tmp')
    tmp.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')
    os.replace(tmp, path)


def digest(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def identity(pid):
    return {'pid':pid, 'starttime':Path(f'/proc/{pid}/stat').read_text().rsplit(')',1)[1].split()[19]}


def command(seed, src, output, source, python, machine):
    return ['nice','-n','19',python,'-m','p4.prototypes.kinematic_handoff.independent',
            '--config',f'{src}/configs/p0-b-independent.yaml','--output',output,'--seed',str(seed),
            '--machine',machine,'--pooling','max','--order','ts','--start','converge',
            '--future','none','--hist-mult','1','--resume-from',source,'--ppo-target','6000']


def ev(task):
    seed, scene = task
    o = BASE/'eval'/f'tsmaxcs6k-s{seed}'/f'{scene}.json'
    o.parent.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, PYTHONPATH=f'{SRC}:{SRC}/third_party/KinematicRL', CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
    tmp = o.with_suffix('.part.json')
    r = subprocess.run(['nice','-n','19',PYTHON,str(SRC/'scripts/futtok/evaluate.py'),'--checkpoint',str(BASE/'runs'/f'tsmaxcs6k-s{seed}'/'policy-6000.zip'),'--scene',scene,'--output',str(tmp)],env=env,capture_output=True,text=True)
    if r.returncode:
        raise RuntimeError(f'{task} exit {r.returncode}: {r.stderr[-1500:]}')
    tmp.rename(o)
    print('evaluated', seed, scene, flush=True)


def compare(new, old):
    diffs = {}
    for scene in SCENES:
        by_metric = {m: [] for m in METRICS}
        for seed in (101,102,103):
            a, b = new[seed,scene], old[seed,scene]
            if ([r['case_id'] for r in a] != list(range(1000,1100)) or
                [r['case_id'] for r in b] != list(range(1000,1100)) or
                [r['initial_state_sha256'] for r in a] != [r['initial_state_sha256'] for r in b] or
                any(r['outcome'] not in METRICS for r in a+b)):
                raise ValueError(f'Invalid pairing: {seed} {scene}')
            for m in METRICS:
                by_metric[m].append(sum(int(x['outcome']==m)-int(y['outcome']==m) for x,y in zip(a,b)))
        diffs[scene] = {m:sum(v)/3 for m,v in by_metric.items()}
        diffs[scene]['per_seed_pp'] = by_metric
    per_seed = [sum(diffs[s]['per_seed_pp']['success'][i] for s in SCENES[1:])/5 for i in range(3)]
    extrap = sum(per_seed)/3
    five = diffs[SCENES[0]]['success']
    return {'criteria':'extrapolation success >= +3 pp and 5C success >= -1 pp',
            'extrap_success_delta_pp':extrap, 'five_c_success_delta_pp':five,
            'seed_extrap_success_delta_pp':per_seed, 'scene_delta_pp':diffs,
            'promoted':extrap >= 3 and five >= -1}


def report():
    new, old = {}, {}
    for seed in (101,102,103):
        for scene in SCENES:
            a = json.loads((BASE/'eval'/f'tsmaxcs6k-s{seed}'/f'{scene}.json').read_text())
            b = json.loads((PREV/f'tsmaxcs-s{seed}'/f'{scene}.json').read_text())
            if a['checkpoint_sha256'] != digest(BASE/'runs'/f'tsmaxcs6k-s{seed}'/'policy-6000.zip') or b['checkpoint_sha256'] != digest(OLD/f'full-tsmaxcs-s{seed}'/'policy-2995.zip'):
                raise ValueError(f'Checkpoint mismatch: {seed} {scene}')
            new[seed,scene], old[seed,scene] = a['rows'], b['rows']
    v = compare(new, old)
    save(BASE/'verdict.json', v)
    lines = ['# tsmaxcs 饱和检查', '', '配对种子 101–103，cases 1000–1099，6000 局版减 2995 局版。',
             f"外推成功率变化：{v['extrap_success_delta_pp']:+.2f} pp；5C：{v['five_c_success_delta_pp']:+.2f} pp。",
             f"预登记晋级：{v['promoted']}。", '', '| 场景 | 成功 Δ pp | 碰撞 Δ pp | 超时 Δ pp |', '|---|---:|---:|---:|']
    for scene, d in v['scene_delta_pp'].items():
        lines.append(f"| {scene} | {d['success']:+.2f} | {d['collision']:+.2f} | {d['timeout']:+.2f} |")
    (BASE/'summary.md').write_text('\n'.join(lines)+'\n')
    return v


def main():
    BASE.mkdir(parents=True, exist_ok=True)
    save(BASE/'chain.pid', identity(os.getpid()))
    workers, logs, errors, bookkeeping = {}, {}, [], []
    try:
        for seed in (101,102,103):
            run = BASE/'runs'/f'tsmaxcs6k-s{seed}'
            if run.exists():
                raise RuntimeError(f'Run already exists: {run}')
        for seed in (101,102):
            if os.getloadavg()[0] > 12:
                raise RuntimeError('Local 1-minute load exceeds 12; refusing to start')
            env = dict(os.environ, PYTHONPATH=f'{SRC}:{SRC}/third_party/KinematicRL', CUDA_VISIBLE_DEVICES='', OMP_NUM_THREADS='1', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='1')
            log = BASE/f'train-s{seed}.log'; logs[seed] = log
            stream = log.open('w')
            cmd = command(seed, SRC, str(BASE/'runs'/f'tsmaxcs6k-s{seed}'), str(OLD/f'full-tsmaxcs-s{seed}'/'policy-2995.zip'), PYTHON, 'local')
            workers[seed] = subprocess.Popen(cmd, cwd=SRC, env=env, stdout=stream, stderr=subprocess.STDOUT)
            stream.close()
            save(BASE/f'train-s{seed}.pid', identity(workers[seed].pid))
            if seed == 101:
                time.sleep(15)
        seed = 103
        log = BASE/'train-s103.log'; logs[seed] = log
        src = REMOTE+'/src'; run = REMOTE+'/runs/tsmaxcs6k-s103'
        cmd = command(seed, src, run, REMOTE+'/policy-2995-s103.zip', REMOTE_PY, 'laptop')
        envs = f'PYTHONPATH={src}:{src}/third_party/KinematicRL CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1'
        script = f'cd {shlex.quote(src)} && echo "$$ $(awk \'{{print $22}}\' /proc/$$/stat)" > {shlex.quote(REMOTE+"/train-s103.pid")} && exec env {envs} {shlex.join(cmd)}'
        stream = log.open('w')
        workers[seed] = subprocess.Popen(['ssh','-o','BatchMode=yes','laptop','bash','-lc',shlex.quote(script)], stdout=stream, stderr=subprocess.STDOUT)
        stream.close()
        save(BASE/'launch.json', {'local':{str(s):identity(workers[s].pid) for s in (101,102)},'laptop_ssh':identity(workers[103].pid),'laptop_pid_file':REMOTE+'/train-s103.pid'})
    except BaseException:
        errors.append(traceback.format_exc())
    for seed, worker in workers.items():
        rc = worker.wait()
        if rc:
            lines = logs[seed].read_text(errors='replace').splitlines()[-30:]
            errors.append(f'Training s{seed} exited {rc}; last 30 lines:\n'+'\n'.join(lines))
    try:
        if 103 in workers:
            (BASE/'runs').mkdir(exist_ok=True)
            try:
                subprocess.run(['rsync','-aL','--protect-args',f'laptop:{REMOTE}/runs/tsmaxcs6k-s103',str(BASE/'runs')+'/'],check=True)
            except Exception:
                errors.append('Laptop weight retrieval failed; original remains on laptop:\n'+traceback.format_exc())
        for seed, worker in workers.items():
            run = BASE/'runs'/f'tsmaxcs6k-s{seed}'
            if worker.returncode and (run/'policy-6000.zip').is_file() and 'Saved policy-6000.zip at' in logs[seed].read_text(errors='replace'):
                bookkeeping.append(f's{seed}: final checkpoint exists despite training process failure; inspect the 30-line training log in error.')
        if errors:
            raise RuntimeError('\n'.join(errors))
        for seed in (101,102,103):
            run = BASE/'runs'/f'tsmaxcs6k-s{seed}'
            data = json.loads((run/'training.json').read_text())
            p = run/data['final_checkpoint']
            if not p.is_file() or p.is_symlink() or data['ppo_episodes'] < 6000 or data['checkpoint_sha256'] != digest(p):
                raise RuntimeError(f'Invalid final checkpoint for {seed}')
            if p.name != 'policy-6000.zip':
                raise RuntimeError(f'Unexpected checkpoint name {p.name}')
        with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
            list(ex.map(ev, [(s,scene) for scene in SCENES for s in (101,102,103)]))
        verdict = report()
        for seed in (101,102,103):
            try:
                run = BASE/'runs'/f'tsmaxcs6k-s{seed}'
                manifest = json.loads((run/'manifest.json').read_text())
                manifest.update(status='COMPLETED', exit_code=0, result_sha256=digest(run/'training.json'), note='Training-only record; paired dev results are stored at chain level.')
                save(run/'manifest.json',manifest)
                save(run/'completion.json',{'state':'COMPLETED','exit_code':0,'manifest_sha256':digest(run/'manifest.json')})
            except Exception:
                bookkeeping.append(f's{seed}: '+traceback.format_exc())
        if bookkeeping:
            raise RuntimeError('Bookkeeping failed; trained checkpoints retained:\n'+'\n'.join(bookkeeping))
        save(BASE/'DONE.json', {'status':'COMPLETED','error':None,'promoted':verdict['promoted'],'bookkeeping_errors':bookkeeping})
    except BaseException:
        save(BASE/'DONE.json', {'status':'FAILED','error':traceback.format_exc(),'bookkeeping_errors':bookkeeping})
        raise


if __name__ == '__main__':
    main()

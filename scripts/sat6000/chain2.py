"""Detached continuation and frozen formal paired evaluation."""
import hashlib
import json
import os
from pathlib import Path
import shlex
import signal
import subprocess
import time
import traceback

import numpy as np

BASE = Path('/home/abc/temp/paper4-transformer/p0/H7/sat6000')
SRC = BASE/'src'
EVAL_SRC = Path('/home/abc/temp/paper4-transformer/p0/E-local/src-c64a5ca')
B = Path('/home/abc/temp/paper4-transformer/p0/B/results-full/runs')
T = Path('/home/abc/temp/paper4-transformer/p0/E-local/runs')
REMOTE = '/home/jasper/temp/paper4/sat6000-v2'
PY = '/home/abc/temp/paper4-transformer/p0/D/venv-sb3/bin/python'
RPY = '/home/jasper/temp/paper4/futtok-r3/venv/bin/python'
SCENES = ('circle_r4_h5','square_w10_h10','circle_r4_h10','square_w10_h20','circle_r6_h12','square_w14_h20')
OUTCOMES = ('ReachGoal','Collision','Timeout')


def sha(path):
    h = hashlib.sha256()
    with open(path,'rb') as f:
        for block in iter(lambda: f.read(1024*1024), b''): h.update(block)
    return h.hexdigest()


def save(path, data):
    path = Path(path); temp = path.with_name(path.name+'.tmp')
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False)+'\n')
    os.replace(temp, path)


def ident(pid):
    s = Path(f'/proc/{pid}/stat').read_text().rsplit(')',1)[1].split()
    return {'pid':pid, 'starttime':s[19], 'session':int(s[3])}


def remote(command, check=True):
    return subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','laptop',command],capture_output=True,text=True,check=check)


def verify_inputs():
    frozen=json.loads((BASE/'preregistration2.json').read_text())
    revision=subprocess.check_output(['git','rev-parse','HEAD'],cwd=SRC,text=True).strip()
    evaluator=subprocess.check_output(['git','rev-parse','HEAD'],cwd=EVAL_SRC,text=True).strip()
    if revision != frozen['source_commit'] or evaluator != frozen['evaluator_commit']:
        raise ValueError('Frozen source commit changed')
    for path, expected in frozen['input_sha256'].items():
        if sha(path) != expected:
            raise ValueError(f'Frozen input changed: {path}')


def loadavg(host):
    if host == 'local': return os.getloadavg()[0]
    return float(remote("cut -d' ' -f1 /proc/loadavg").stdout.strip())


def run_command(arm, seed, host):
    local = host == 'local'
    src = str(SRC) if local else REMOTE+'/src'
    run = str(BASE/'runs'/f'{arm}6k-s{seed}') if local else f'{REMOTE}/runs/{arm}6k-s{seed}'
    source = str((T/f'full-tsmaxcs-s{seed}' if arm=='tsmaxcs' else B/f'full-s{seed}')/'policy-2995.zip') if local else f'{REMOTE}/weights/{arm}-s{seed}.zip'
    py = PY if local else RPY
    flags = ['--pooling','max','--order','ts','--repr','world','--start','converge'] if arm=='tsmaxcs' else ['--pooling','mean','--order','st','--repr','world','--start','circle']
    return src, ['env',f'PYTHONPATH={src}:{src}/third_party/KinematicRL','CUDA_VISIBLE_DEVICES=','OMP_NUM_THREADS=2','OPENBLAS_NUM_THREADS=1','MKL_NUM_THREADS=1',
                 'nice','-n','19',py,'-m','p4.prototypes.kinematic_handoff.independent','--config',f'{src}/configs/p0-b-independent.yaml',
                 '--output',run,'--seed',str(seed),'--machine',host,*flags,'--future','none','--hist-mult','1','--resume-from',source,'--ppo-target','6000']


def start_train(arm, seed, host):
    src, cmd = run_command(arm, seed, host)
    name = f'{arm}6k-s{seed}'
    log = BASE/'jobs2'/f'{name}.log'; log.parent.mkdir(exist_ok=True)
    if host == 'local':
        command = ['setsid','nohup',*cmd]
        cwd = src
    else:
        marker = f'{REMOTE}/jobs/{name}.pid'
        inner = f'cd {shlex.quote(src)} && printf "%s %s\\n" "$$" "$(awk \'{{print $22}}\' /proc/$$/stat)" > {shlex.quote(marker)} && exec {shlex.join(cmd)}'
        outer = shlex.join(['setsid','--wait','nohup','bash','-c',inner])
        command = ['setsid','nohup','ssh','-o','BatchMode=yes','-o','ConnectTimeout=10','laptop',outer]
        cwd = None
    with log.open('w') as f:
        proc = subprocess.Popen(command, cwd=cwd, stdin=subprocess.DEVNULL, stdout=f, stderr=subprocess.STDOUT)
    return {'arm':arm,'seed':seed,'host':host,'proc':proc,'log':log,'stopped':False}


def remote_signal(job, sig):
    marker = f"{REMOTE}/jobs/{job['arm']}6k-s{job['seed']}.pid"
    script = f'read p t < {shlex.quote(marker)} && [ "$(awk \'{{print $22}}\' /proc/$p/stat 2>/dev/null)" = "$t" ] && kill -{sig} -- -$p'
    r = remote('bash -c '+shlex.quote(script), check=False)
    if r.returncode: raise RuntimeError(f"Cannot {sig} own laptop worker {job['arm']} {job['seed']}: {r.stderr}")


def set_paused(job, paused):
    if job['stopped'] == paused: return
    sig = 'STOP' if paused else 'CONT'
    if job['host'] == 'local':
        os.killpg(job['proc'].pid, getattr(signal, 'SIG'+sig))
    else:
        remote_signal(job, sig)
    job['stopped'] = paused


def train_all():
    queue = [('tsmaxcs',104),('tsmaxcs',105)] + [('B',s) for s in range(101,106)]
    active, failed, last_start = [], [], 0.0
    while queue or active:
        for job in active[:]:
            rc = job['proc'].poll()
            if rc is not None:
                active.remove(job)
                if job['host']=='laptop':
                    target = BASE/'runs'/f"{job['arm']}6k-s{job['seed']}"
                    r = subprocess.run(['rsync','-aL','--protect-args',f"laptop:{REMOTE}/runs/{target.name}",str(target.parent)+'/'],capture_output=True,text=True)
                    if r.returncode:
                        failed.append(f"{target.name}: weight retrieval failed (remote copy retained): {r.stderr}")
                run=BASE/'runs'/f"{job['arm']}6k-s{job['seed']}"
                if rc:
                    lines = job['log'].read_text(errors='replace').splitlines()[-30:]
                    category = 'BOOKKEEPING: final checkpoint exists; retained. ' if (run/'policy-6000.zip').is_file() else 'TRAINING: '
                    failed.append(f"{category}{job['arm']} s{job['seed']} exit {rc}:\n"+'\n'.join(lines))
                else:
                    try:
                        result=json.loads((run/'training.json').read_text())
                        checkpoint=run/result['final_checkpoint']
                        if result['ppo_episodes'] < 6000 or result['final_checkpoint'] != 'policy-6000.zip' or sha(checkpoint)!=result['checkpoint_sha256']:
                            raise ValueError(f'Invalid checkpoint record {run}')
                    except Exception:
                        failed.append(f'BOOKKEEPING: {run}: '+traceback.format_exc())
        if failed and not active:
            raise RuntimeError('\n'.join(failed))
        loads = {h:loadavg(h) for h in ('local','laptop')}
        for job in active:
            limit = 11.5 if job['host']=='local' else 4.5
            if loads[job['host']] > limit and not job['stopped']:
                set_paused(job, True)
            elif loads[job['host']] < limit-0.5 and job['stopped']:
                set_paused(job, False)
        if not failed and queue and time.monotonic()-last_start >= 15:
            for host, limit in (('local',11.5),('laptop',4.5)):
                if sum(j['host']==host for j in active)<2 and loads[host] <= limit-1:
                    arm,seed=queue.pop(0)
                    try:
                        job=start_train(arm,seed,host); active.append(job); last_start=time.monotonic()
                        save(BASE/'jobs2'/f'{arm}6k-s{seed}.launch.json',{'host':host, **ident(job['proc'].pid)})
                        print('started',arm,seed,host,flush=True)
                    except Exception:
                        failed.append(f'TRAINING: launch {arm} {seed}: '+traceback.format_exc())
                    break
        if queue or active: time.sleep(5)


def eval_all():
    queue=[(arm,s,scene) for arm in ('tsmaxcs','B') for s in range(101,106) for scene in SCENES]
    active=[]; failed=[]
    env=dict(os.environ,PYTHONPATH=f'{EVAL_SRC}:{EVAL_SRC}/third_party/KinematicRL',CUDA_VISIBLE_DEVICES='',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1')
    while queue or active:
        for job in active[:]:
            rc=job['proc'].poll()
            if rc is not None:
                active.remove(job)
                if rc:
                    failed.append(f"{job['name']} exit {rc}:\n"+'\n'.join(job['log'].read_text(errors='replace').splitlines()[-30:]))
        if failed and not active:
            raise RuntimeError('\n'.join(failed))
        load=loadavg('local')
        for job in active:
            if load>11.5 and not job['stopped']: set_paused(job,True)
            elif load<11 and job['stopped']: set_paused(job,False)
        if not failed and queue and len(active)<8 and load<10.5:
            arm,seed,scene=queue.pop(0); name=f'{arm}6k-s{seed}-{scene}'
            ck=BASE/'runs'/f'{arm}6k-s{seed}'/'policy-6000.zip'
            out=BASE/'formal'/'eval'/f'{arm}6k-s{seed}'/'ppo'/scene/'0-500'
            log=BASE/'jobs2'/f'eval-{name}.log'
            command=['setsid','nohup','nice','-n','19',PY,'-m','p4.prototypes.kinematic_handoff.traj_record','--policy',f'{arm}6k-s{seed}-ppo','--checkpoint',str(ck),'--expected-sha256',sha(ck),'--scene',scene,'--cases','0:500','--output',str(out)]
            try:
                with log.open('w') as f:
                    proc=subprocess.Popen(command,cwd=EVAL_SRC,env=env,stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT)
                active.append({'name':name,'proc':proc,'log':log,'host':'local','stopped':False})
            except Exception:
                failed.append(f'Failed to launch {name}: '+traceback.format_exc())
        if queue or active: time.sleep(5)


def load_rows(root, seed, scene, ck):
    files=sorted((root/'ppo'/scene).glob('*/cases.jsonl'))
    rows=sorted((json.loads(line) for p in files for line in p.read_text().splitlines()),key=lambda r:r['case_id'])
    if [r['case_id'] for r in rows]!=list(range(500)) or any(r['scene']!=scene or r['outcome'] not in OUTCOMES or r['checkpoint_sha256']!=ck for r in rows):
        raise ValueError(f'Invalid cases: {root} {scene}')
    return np.array([[100.0*(r['outcome']==o) for o in OUTCOMES] for r in rows]),[r['initial_state_sha256'] for r in rows]


def bootstrap(data):
    rng=np.random.default_rng(20261216); si=rng.integers(0,5,(10000,5)); ci={s:rng.integers(0,500,(10000,500)) for s in SCENES}
    result={}
    for a,b in [('tsmaxcs6k','tsmaxcs3k'),('tsmaxcs6k','B6k'),('B6k','B3k')]:
        comp={}
        for label, scenes in [('extrapolation',SCENES[1:]),('5C',SCENES[:1])]:
            diffs=[data[a][s]-data[b][s] for s in scenes]
            point=np.stack([x.mean(axis=(0,1)) for x in diffs]).mean(axis=0); boots=np.empty((10000,3))
            for i in range(0,10000,250):
                boots[i:i+250]=np.stack([d[si[i:i+250,:,None],ci[s][i:i+250,None,:]].mean(axis=(1,2)) for s,d in zip(scenes,diffs)]).mean(axis=0)
            comp[label]={m:{'mean_pp':float(point[k]),'bootstrap_mean_pp':float(boots[:,k].mean()),'ci95_pp':[float(x) for x in np.percentile(boots[:,k],[2.5,97.5])]} for k,m in enumerate(('success','collision','timeout'))}
        result[f'{a}-{b}']=comp
    return result


def report():
    data={a:{} for a in ('tsmaxcs6k','tsmaxcs3k','B6k','B3k')}; hashes={}
    for arm in data:
        for scene in SCENES:
            arrays=[]
            for seed in range(101,106):
                old=arm.endswith('3k'); kind=arm[:-2]
                ck=(T/f'full-tsmaxcs-s{seed}'/'policy-2995.zip' if kind=='tsmaxcs' else B/f'full-s{seed}'/'policy-2995.zip') if old else BASE/'runs'/f'{kind}6k-s{seed}'/'policy-6000.zip'
                root=(T/f'full-tsmaxcs-s{seed}-eval' if kind=='tsmaxcs' else B/f'full-s{seed}-eval') if old else BASE/'formal'/'eval'/f'{kind}6k-s{seed}'
                arr,h=load_rows(root,seed,scene,sha(ck)); arrays.append(arr)
                key=(seed,scene)
                if key in hashes and hashes[key]!=h: raise ValueError(f'Initial state mismatch {arm} {seed} {scene}')
                hashes[key]=h
            data[arm][scene]=np.stack(arrays)
    comparisons=bootstrap(data); primary=comparisons['tsmaxcs6k-tsmaxcs3k']
    success=primary['extrapolation']['success']; five=primary['5C']['success']['bootstrap_mean_pp']
    promoted=success['mean_pp']>0 and success['ci95_pp'][0]>0 and five>=-1
    result={'comparisons':comparisons,'enter_second_step':promoted,'bootstrap_replicates':10000,'bootstrap_seed':20261216,'criteria':'extrapolation success mean > 0, 95% CI lower > 0, 5C bootstrap mean >= -1 pp'}
    save(BASE/'formal'/'verdict.json',result)
    lines=['# 饱和检查正式评测','',f'进入第二步：{promoted}；5C bootstrap 均值 {five:+.3f} pp。', '', '| 对比 | 范围 | 指标 | 均值差 pp | 95% CI pp |','|---|---|---|---:|---:|']
    for comparison,c in comparisons.items():
        for region,metrics in c.items():
            for metric,v in metrics.items(): lines.append(f"| {comparison} | {region} | {metric} | {v['mean_pp']:+.2f} | [{v['ci95_pp'][0]:+.2f}, {v['ci95_pp'][1]:+.2f}] |")
    (BASE/'formal'/'summary.md').write_text('\n'.join(lines)+'\n')


def main():
    save(BASE/'chain2.pid',ident(os.getpid()))
    stage='training'
    try:
        verify_inputs(); train_all()
        stage='evaluation'; eval_all()
        stage='bookkeeping'; verify_inputs(); report()
        for arm,seed in [('tsmaxcs',104),('tsmaxcs',105)]+[('B',s) for s in range(101,106)]:
            run=BASE/'runs'/f'{arm}6k-s{seed}'
            manifest=json.loads((run/'manifest.json').read_text()); manifest.update(status='COMPLETED',exit_code=0,result_sha256=sha(run/'training.json'),note='Training record; formal results are in chain2 formal directory.')
            save(run/'manifest.json',manifest);save(run/'completion.json',{'state':'COMPLETED','exit_code':0,'manifest_sha256':sha(run/'manifest.json')})
        save(BASE/'DONE2.json',{'status':'COMPLETED','error':None,'stage':None})
    except BaseException:
        err=traceback.format_exc(); failure='bookkeeping' if 'BOOKKEEPING:' in err else stage
        save(BASE/'DONE2.json',{'status':'FAILED','error':err,'stage':failure});raise


if __name__=='__main__': main()

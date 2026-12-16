"""Resume existing training and dispatch remaining work to available hosts."""
import concurrent.futures
import importlib.util
import json
import os
from pathlib import Path
import shlex
import subprocess
import time
import traceback

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('futtok_r2', HERE/'futtok-chain.py')
old = importlib.util.module_from_spec(spec); spec.loader.exec_module(old)
Q = shlex.quote
A, OUT, SRC = old.A, old.OUT, HERE.parents[1]
ROOTS = {'school':'/home/poult/Jasper的文档/paper4/futtok/learn',
         'local':str(OUT/'work-futlearn'), '4090':'/home/abc/temp/paper4/futtok-r3',
         'laptop':'/home/jasper/temp/paper4/futtok-learn'}
PYS = {'school':old.PYS['school'], 'local':old.PYS['local'],
       '4090':ROOTS['4090']+'/venv/bin/python', 'laptop':'/home/jasper/temp/paper4/futtok-r3/venv/bin/python'}
BASE_PY = {'4090':'/root/miniconda3/envs/mamba/bin/python', 'laptop':'/home/jasper/miniconda3/envs/cc310/bin/python'}
MAX = {'school':4, 'local':3, '4090':3, 'laptop':2}
STATE, DONE = A/'futtok-chain-r3-state.json', A/'futtok-DONE-r3.json'
PIDFILE = A/'futtok-chain-r3.pid'
HANDOFF = A/'futtok-chain-r3-before-learn.json'
EXISTING = {('futcv',101):2537730,('futcv',102):2537783,('futcv',103):207302,
            ('histlong',101):2537826,('histlong',102):207333,('histlong',103):2539889}
STARTTICKS = {('futcv',101):'113028085',('futcv',102):'113029729',('futcv',103):'52125175',
              ('histlong',101):'113031420',('histlong',102):'52127361',('histlong',103):'113119269'}
MIGRATION = ['train 31ab2e2dfcf40f5b8f3ba8255fbfac7914dc7743f7cdc49f5ecd38ac42c9203c',
             'square 0f41d44154cabe704dadc065a05e4a06b8000897553d413ab9471a39c8d0a805']


def call(host, script): return old.call(host, script)


def adopt_jobs(previous):
    jobs = []
    for item in previous['jobs']:
        key = (item['arm'], item['seed'])
        if key not in EXISTING or item['pid'] != EXISTING[key]: raise RuntimeError('Unexpected prior job')
        s = old.probe(item['host'], item['stem'])
        if not s['ident'] or int(s['ident'][0]) != item['pid'] or not (s['alive'] or s['exit'] == '0'):
            raise RuntimeError('Prior job identity or status mismatch')
        if s['ident'][1] != STARTTICKS[key] or item.get('ticks', STARTTICKS[key]) != s['ident'][1]:
            raise RuntimeError('Prior job starttime changed')
        jobs.append(dict(item, ticks=s['ident'][1], adopted=True))
    if len(jobs) != 6 or len({(j['arm'], j['seed']) for j in jobs}) != 6:
        raise RuntimeError('Expected six unique existing jobs')
    return jobs


def admit(host):
    code = "import os,json,shutil; m=next(int(x.split()[1]) for x in open('/proc/meminfo') if x.startswith('MemAvailable:')); print(json.dumps([os.getloadavg()[0],m,shutil.disk_usage('/').free]))"
    load, mem, disk = json.loads(call(host, 'python3 -c '+Q(code)))
    if host in ('local','4090'):
        used = int(call(host, 'nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits').splitlines()[0])
        if used > (9500 if host == 'local' else 20000): return False
    limit, mem_gib, disk_gib = {'local':(11,6,1), 'school':(11,6,1), '4090':(6.5,8,3.5), 'laptop':(4.5,3.5,1)}[host]
    return load <= limit and mem >= mem_gib*1024*1024 and disk >= disk_gib*1024**3


def runtime(host):
    b, py = ROOTS[host], PYS[host]
    try:
        s = call(host, Q(py)+' -c '+Q('import torch,numpy,rvo2,stable_baselines3; print(torch.__version__,numpy.__version__,stable_baselines3.__version__)'))
        if s == '2.3.1+cpu 1.24.4 2.6.0': return
    except Exception:
        pass
    init = 'set -e; mkdir -p '+Q(b)+'; if test ! -e '+Q(b+'/venv')+'; then '+Q(BASE_PY[host])+' -m venv --without-pip '+Q(b+'/venv')+'; fi'
    call(host,init)
    dest=b+'/venv/lib/python3.10/site-packages'
    source='/home/poult/Jasper的文档/paper4'
    for directory,exclude in (('jasper_p4','--exclude=torch --exclude=torchgen --exclude=functorch --exclude="torch-*.dist-info"'),
                              ('W4-kinematic/jasper_w4_kinematic','--exclude=jasper_p4_readonly.pth')):
        source_dir=source+'/'+directory+'/lib/python3.10/site-packages'
        command='set -o pipefail; ssh school nice -n 19 tar --exclude=__pycache__ --exclude="*.pyc" '+exclude+' -C '+Q(source_dir)+' -cf - . | ssh '+Q(host)+' nice -n 19 tar -C '+Q(dest)+' -xf -'
        subprocess.run(['bash','-c',command],check=True,timeout=1800)
    version=call(host,'CUDA_VISIBLE_DEVICES= PYTHONNOUSERSITE=1 '+Q(py)+' -c '+Q('import torch,numpy,rvo2,stable_baselines3; print(torch.__version__,numpy.__version__,stable_baselines3.__version__)'))
    if version != '2.3.1+cpu 1.24.4 2.6.0': raise RuntimeError('Runtime version mismatch: '+version)


def prepare(host, commit, bundle):
    b=ROOTS[host]
    if host=='local':
        Path(b).mkdir(parents=True,exist_ok=True); (Path(b)/'expert').mkdir(exist_ok=True)
        if not (Path(b)/'src').exists(): (Path(b)/'src').symlink_to(SRC,target_is_directory=True)
        (Path(b)/'commit').write_text(commit+'\n')
        for seed in (101,102,103):
            for ext in ('npz','pkl'):
                src=old.BASE/'expert'/f's{seed}.{ext}'; dst=Path(b)/'expert'/f's{seed}.{ext}'
                if not dst.exists(): dst.symlink_to(src.resolve())
        return
    if host != 'school':
        while not admit(host):
            time.sleep(15)
        runtime(host)
    call(host,'mkdir -p '+Q(b+'/expert')+' '+Q(b+'/jobs')+' '+Q(b+'/runs'))
    subprocess.run(['rsync','-aL','--protect-args',str(bundle),host+':'+b+'/source.bundle'],check=True,timeout=1800)
    call(host,'set -e; test ! -e '+Q(b+'/src')+'; git clone -q -b futlearn '+Q(b+'/source.bundle')+' '+Q(b+'/src')+"; printf '%s\\n' "+Q(commit)+' > '+Q(b+'/commit'))
    for seed in (101,102,103):
        for ext in ('npz','pkl'):
            src=old.BASE/'expert'/f's{seed}.{ext}'; dst=b+f'/expert/s{seed}.{ext}'
            subprocess.run(['rsync','-aL','--protect-args',str(src),host+':'+dst],check=True,timeout=1800)
            if call(host,'sha256sum '+Q(dst)).split()[0] != old.digest(src): raise RuntimeError('Cache transfer mismatch')
    env='export CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH='+Q(b+'/src:'+b+'/src/third_party/KinematicRL')+'; '
    observed=call(host,env+Q(PYS[host])+' '+Q(b+'/src/scripts/futtok/migration.py')).splitlines()
    if observed != MIGRATION: raise RuntimeError('Cross-machine trajectory mismatch: '+repr(observed))


def main():
    if not HANDOFF.exists() or DONE.exists(): raise RuntimeError('Missing r3 handoff or r3 already finished')
    ticks=Path('/proc/self/stat').read_text().rsplit(')',1)[1].split()[19]
    PIDFILE.write_text(f'{os.getpid()} {ticks}\n')
    jobs=[]; evals=[]; futures={}; failures={}; ready=set(); last={h:0. for h in ROOTS}
    try:
        if old.digest(OUT/'criteria.json') != old.CRITERIA: raise RuntimeError('Criteria hash changed')
        if subprocess.check_output(['git','status','--porcelain','--untracked-files=all'],cwd=SRC,text=True).strip(): raise RuntimeError('Dirty source')
        commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=SRC,text=True).strip()
        jobs=adopt_jobs(json.loads(HANDOFF.read_text()))
        bundle=OUT/'futtok-src-learn.bundle'
        subprocess.run(['git','bundle','create',str(bundle),'futlearn'],cwd=SRC,check=True,timeout=30)
        prepare('local',commit,bundle); ready.add('local')
        pool=concurrent.futures.ThreadPoolExecutor(max_workers=2)
        futures={pool.submit(prepare,h,commit,bundle):h for h in ('school','laptop')}
        pending=[('futlearn',101),('futlearn',102),('futlearn',103)]
        smoke_ok=False
        while pending:
            for f,h in list(futures.items()):
                if f.done():
                    try: f.result(); ready.add(h); print('ready',h,flush=True)
                    except Exception as exc: failures[h]=repr(exc); print('deployment failed',h,repr(exc),flush=True)
                    del futures[f]
            for j in jobs:
                s=old.probe(j['host'],j['stem'])
                if s['exit'] not in (None,'0') or s['exit'] is None and not s['alive'] and time.time()-j['started']>30: raise RuntimeError('Training failed: '+str(j)+' '+str(s))
            hosts = ('school','laptop','local')
            for host in hosts:
                if not pending or host not in ready or time.monotonic()-last[host]<15 or sum(j['host']==host and old.probe(host,j['stem'])['alive'] for j in jobs)>=MAX[host] or not admit(host): continue
                if not smoke_ok:
                    b=ROOTS[host]; path=b+'/smoke-futlearn-s101'; log=b+'/smoke-futlearn-s101.log'
                    env='cd '+Q(b+'/src')+'; export PYTHONPATH='+Q(b+'/src:'+b+'/src/third_party/KinematicRL')+' CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1; '
                    cmd=env+'timeout --signal=TERM 30s nice -n 19 '+Q(PYS[host])+' -m p4.prototypes.kinematic_handoff.independent --config configs/p0-b-independent.yaml --output '+Q(path)+' --seed 101 --machine '+host+' --pooling max --order ts --start converge --future learn --hist-mult 1 --expert-cache '+Q(b+'/expert/s101.npz')+' --expert-state '+Q(b+'/expert/s101.pkl')+' > '+Q(log)+' 2>&1; r=$?; cat '+Q(log)+'; exit "$r"'
                    shell=['bash','-c',cmd] if host=='local' else ['ssh','-oBatchMode=yes','-oConnectTimeout=8',host,'bash -c '+Q(cmd)]
                    smoke=subprocess.run(shell,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,timeout=45)
                    if smoke.returncode!=124 or 'future BC update complete' not in smoke.stdout or 'FutureLearnEncoder' not in smoke.stdout: raise RuntimeError('futlearn smoke failed: '+smoke.stdout[-3000:])
                    smoke_ok=True; last[host]=time.monotonic(); print('futlearn smoke passed',host,flush=True); continue
                arm,seed=pending.pop(0); b=ROOTS[host]; stem=f'{b}/jobs/{arm}-s{seed}'
                cmd='bash '+Q(b+'/src/scripts/futtok/train.sh')+' '+Q(b)+' '+Q(PYS[host])+' '+Q(arm)+' '+str(seed)+' '+('1' if host in ('4090','local') else '2')+' '+host
                pid=old.launch(host,stem,cmd); jobs.append({'arm':arm,'seed':seed,'host':host,'stem':stem,'pid':pid,'started':time.time(),'adopted':False}); last[host]=time.monotonic()
                print('training',arm,seed,host,pid,flush=True)
            old.save(STATE,{'status':'LAUNCHING','jobs':jobs,'pending':pending,'ready':sorted(ready),'deployment_failures':failures,'futlearn':'smoke passed' if smoke_ok else 'awaiting smoke','commit':commit})
            if pending: time.sleep(10)
        old.save(STATE,{'status':'TRAINING','jobs':jobs,'futlearn':'running','commit':commit})
        while True:
            statuses=[old.probe(j['host'],j['stem']) for j in jobs]
            if any(s['exit'] not in (None,'0') or s['exit'] is None and not s['alive'] and time.time()-j['started']>30 for s,j in zip(statuses,jobs)): raise RuntimeError('Training failed: '+str(statuses))
            if all(s['exit']=='0' for s in statuses): break
            time.sleep(30)
        weights=OUT/'weights-r3'; weights.mkdir(exist_ok=True)
        for j in jobs:
            arm,seed,host=j['arm'],j['seed'],j['host']; remote_run=j['stem'].replace('/jobs/','/runs/')
            local_run=OUT/'runs-r3'/f'{arm}-s{seed}'; local_run.mkdir(parents=True,exist_ok=True)
            for f in ('result.json','manifest.json'):
                source=remote_run+'/'+f
                if host=='local': source_path=Path(source); (local_run/f).write_bytes(source_path.read_bytes())
                else: subprocess.run(['rsync','-aL','--protect-args',host+':'+source,str(local_run/f)],check=True,timeout=1800)
            result=json.loads((local_run/'result.json').read_text()); manifest=json.loads((local_run/'manifest.json').read_text())
            if result['status']!='COMPLETED' or manifest['status']!='COMPLETED' or result['ppo_episodes']<2995 or result['start']!='converge': raise RuntimeError('Invalid completed run '+str(j))
            checkpoint=result['final_checkpoint']
            if Path(checkpoint).name!=checkpoint: raise RuntimeError('Invalid checkpoint path')
            target=weights/f'{arm}-s{seed}.zip'
            if host=='local': target.symlink_to(Path(remote_run)/checkpoint)
            else: subprocess.run(['rsync','-aL','--protect-args',host+':'+remote_run+'/'+checkpoint,str(target)],check=True,timeout=1800)
        for seed in (101,102,103):
            (weights/f'tsmaxcs-s{seed}.zip').symlink_to(Path('/home/abc/temp/paper4-transformer/p0/E-local/runs')/f'full-tsmaxcs-s{seed}'/'policy-2995.zip')
        synced={'local'}
        def sync_weights(host):
            b=ROOTS[host]; call(host,'mkdir -p '+Q(b+'/weights-r3'))
            for arm in ('tsmaxcs','futcv','histlong','futlearn'):
                for seed in (101,102,103):
                    src=weights/f'{arm}-s{seed}.zip'; dst=b+f'/weights-r3/{arm}-s{seed}.zip'
                    subprocess.run(['rsync','-aL','--protect-args',str(src),host+':'+dst],check=True,timeout=1800)
                    if call(host,'sha256sum '+Q(dst)).split()[0]!=old.digest(src): raise RuntimeError('Checkpoint transfer mismatch')
        for host in sorted(ready-{'local'}): sync_weights(host); synced.add(host)
        tasks=[(arm,seed,scene) for arm in ('tsmaxcs','futcv','histlong','futlearn') for seed in (101,102,103) for scene in old.SCENES]
        completed=0
        while tasks or evals:
            for f,h in list(futures.items()):
                if f.done():
                    try: f.result(); ready.add(h); sync_weights(h); synced.add(h)
                    except Exception as exc: failures[h]=repr(exc)
                    del futures[f]
            for e in evals[:]:
                s=old.probe(e['host'],e['stem'])
                if s['exit'] not in (None,'0') or s['exit'] is None and not s['alive'] and time.time()-e['started']>30: raise RuntimeError('Evaluation failed: '+str(e)+' '+str(s))
                if s['exit']=='0':
                    if e['host']!='local':
                        dest=OUT/'eval'/f"{e['arm']}-s{e['seed']}"; dest.mkdir(parents=True,exist_ok=True)
                        src=ROOTS[e['host']]+f"/eval/{e['arm']}-s{e['seed']}/{e['scene']}.json"
                        subprocess.run(['rsync','-aL','--protect-args',e['host']+':'+src,str(dest)+'/'],check=True,timeout=1800)
                    completed+=1; evals.remove(e)
            for host in ('school','4090','laptop','local'):
                if not tasks or host not in synced or sum(e['host']==host for e in evals)>=2 or time.monotonic()-last[host]<15 or not admit(host): continue
                arm,seed,scene=tasks.pop(0); b=ROOTS[host]; stem=f'{b}/jobs/eval-{arm}-s{seed}-{scene}'
                target=(str(OUT) if host=='local' else b)+f'/eval/{arm}-s{seed}/{scene}.json'
                checkpoint=(str(weights) if host=='local' else b+'/weights-r3')+f'/{arm}-s{seed}.zip'
                env='export PYTHONPATH='+Q(b+'/src:'+b+'/src/third_party/KinematicRL')+' CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1; '
                cmd='printf "%s %s\\n" "$$" "$(awk \'{print $22}\' /proc/$$/stat)" > '+Q(stem+'.identity')+'; '+env+'nice -n 19 '+Q(PYS[host])+' '+Q(b+'/src/scripts/futtok/evaluate.py')+' --checkpoint '+Q(checkpoint)+' --scene '+Q(scene)+' --output '+Q(target)+'; r=$?; echo "$r" > '+Q(stem+'.exit')+'; exit "$r"'
                pid=old.launch(host,stem,cmd); evals.append({'arm':arm,'seed':seed,'scene':scene,'host':host,'stem':stem,'pid':pid,'started':time.time(),'adopted':False}); last[host]=time.monotonic()
            old.save(STATE,{'status':'EVALUATING','jobs':jobs,'evals':evals,'completed':completed,'remaining':len(tasks),'futlearn':'trained','commit':commit})
            if tasks or evals: time.sleep(10)
        import sys
        sys.path.insert(0,str(SRC/'scripts/futtok'))
        from report import make_report
        verdict=make_report(OUT,['futcv','histlong','futlearn'])
        old.save(DONE,{'status':'COMPLETED','jobs':jobs,'verdict_path':str(OUT/'verdict.json'),'verdict':verdict,'commit':commit})
    except BaseException:
        error=traceback.format_exc(); print(error,flush=True)
        old.stop([j for j in jobs+evals if not j.get('adopted')])
        old.save(DONE,{'status':'FAILED','jobs':jobs,'error':error,'verdict':None,'verdict_path':str(OUT/'verdict.json')})
        raise


if __name__=='__main__': main()

#!/usr/bin/env python3
"""Launch selected futtok seeds and their paired six-scene development evaluations."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shlex
import subprocess
import sys
import time
import traceback

A = Path('/home/abc/temp/paper4-transformer/p0/H6/auto-chain')
OUT = Path('/home/abc/temp/paper4-transformer/p0/H6/futtok-smoke')
SRC = Path('/home/abc/temp/paper4-transformer/p0/H6/futtok-src')
BASE = OUT/'work-r2'
REMOTE = '/home/poult/Jasper的文档/paper4/futtok/attempt2'
PYS = {'local':'/home/abc/temp/paper4-transformer/p0/D/venv-sb3/bin/python',
       'school':'/home/poult/Jasper的文档/paper4/W4-kinematic/jasper_w4_kinematic/bin/python'}
SCENES = ('circle_r4_h5', 'square_w10_h10', 'circle_r4_h10', 'square_w10_h20', 'circle_r6_h12', 'square_w14_h20')
CRITERIA = '5371f9941b2d7195050cbb0749c7aa6399a00ceac7dda79e20ad8b0b196f9dee'
CACHES = {101:'8e8561d3cf200767', 102:'8a819b9faa882593', 103:'8d98d1f8253a62a9'}
Q = shlex.quote


def call(host, script):
    cmd = ['bash','-c',script] if host == 'local' else ['ssh','-oBatchMode=yes','-oConnectTimeout=8',host,'bash -c '+Q(script)]
    return subprocess.run(cmd, check=True, text=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=30).stdout.strip()


def root(host): return str(BASE) if host == 'local' else REMOTE


def save(path, obj):
    tmp = Path(str(path)+'.tmp'); tmp.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False)+'\n'); os.replace(tmp,path)


def digest(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def resource(host):
    code = "import os,json,shutil; m=next(int(x.split()[1]) for x in open('/proc/meminfo') if x.startswith('MemAvailable:')); print(json.dumps([os.getloadavg()[0],m,shutil.disk_usage('/').free]))"
    load,mem,disk = json.loads(call(host,'python3 -c '+Q(code)))
    if host == 'local':
        gpu = int(call(host,"nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits").splitlines()[0])
        return load <= 11 and mem >= 6*1024*1024 and gpu <= 9500 and disk >= 1024**3
    return load <= 11 and mem >= 6*1024*1024 and disk >= 1024**3


def probe(host, stem):
    code = """import json,sys
from pathlib import Path
p=Path(sys.argv[1]); i=Path(str(p)+'.identity'); e=Path(str(p)+'.exit')
try: ident=i.read_text().split()
except OSError: ident=[]
try: status=e.read_text().strip()
except OSError: status=None
try: ticks=Path('/proc/'+ident[0]+'/stat').read_text().rsplit(')',1)[1].split()[19]
except (OSError,IndexError): ticks=None
print(json.dumps({'ident':ident,'exit':status,'alive':len(ident)==2 and ident[1]==ticks}))"""
    return json.loads(call(host,'python3 -c '+Q(code)+' '+Q(stem)))


def launch(host, stem, command, threads=1):
    if probe(host,stem)['ident'] or probe(host,stem)['exit'] is not None:
        raise RuntimeError('Existing job '+stem)
    code = 'mkdir -p '+Q(str(Path(stem).parent))+'; setsid nohup nice -n 19 bash -c '+Q(command)+' > '+Q(stem+'.log')+' 2>&1 < /dev/null & echo $!'
    return int(call(host,code).splitlines()[-1])


def stop(jobs):
    for job in jobs:
        try:
            state = probe(job['host'],job['stem'])
            if state['alive'] and int(state['ident'][0]) == job['pid']:
                call(job['host'],'kill -TERM -- -'+str(job['pid'])+' || true')
        except Exception as exc:
            print('stop failed',repr(exc),flush=True)


def prepare(commit):
    BASE.mkdir(parents=True,exist_ok=True)
    (BASE/'expert').mkdir(exist_ok=True)
    link=BASE/'src'
    if not link.exists(): link.symlink_to(SRC, target_is_directory=True)
    (BASE/'commit').write_text(commit+'\n')
    for seed in (101,102,103):
        path=BASE/'expert'/f's{seed}.npz'
        if not path.exists(): path.symlink_to(Path('/home/abc/temp/paper4-transformer/p0/E-local/runs')/f'full-tsmaxcs-s{seed}'/'expert_ilqr.npz')
        state=BASE/'expert'/f's{seed}.pkl'
        if not state.exists(): state.symlink_to(Path('/home/abc/temp/paper4-transformer/p0/H6/expert-cache')/CACHES[seed]/'state.pkl')
    bundle=OUT/'futtok-src-r2.bundle'
    subprocess.run(['git','bundle','create',str(bundle),'futtok'],cwd=SRC,check=True,timeout=30)
    call('school','mkdir -p '+Q(REMOTE+'/expert')+' '+Q(REMOTE+'/jobs')+' '+Q(REMOTE+'/runs'))
    subprocess.run(['rsync','-aL','--protect-args',str(bundle),'school:'+REMOTE+'/source.bundle'],check=True,timeout=300)
    call('school','set -e; if test ! -e '+Q(REMOTE+'/src')+'; then git clone -q -b futtok '+Q(REMOTE+'/source.bundle')+' '+Q(REMOTE+'/src')+'; fi; test "$(git -C '+Q(REMOTE+'/src')+' rev-parse HEAD)" = '+Q(commit)+'; test -z "$(git -C '+Q(REMOTE+'/src')+' status --porcelain --untracked-files=all)"'+"; printf '%s\\n' "+Q(commit)+' > '+Q(REMOTE+'/commit'))
    for seed in (101,102,103):
        for ext in ('npz','pkl'):
            subprocess.run(['rsync','-aL','--protect-args',str(BASE/'expert'/f's{seed}.{ext}'),'school:'+REMOTE+f'/expert/s{seed}.{ext}'],check=True,timeout=300)
            if call('school','sha256sum '+Q(REMOTE+f'/expert/s{seed}.{ext}')).split()[0] != digest(BASE/'expert'/f's{seed}.{ext}'):
                raise RuntimeError('Expert cache transfer mismatch')
    if call('school',Q(PYS['school'])+' -c '+Q('import torch,rvo2,stable_baselines3; print("ok")')) != 'ok':
        raise RuntimeError('School runtime failed')


def main(arms):
    group='-'.join(arms)+'-r2'; state_path=A/f'futtok-chain-{group}-state.json'; done=A/f'futtok-DONE-{group}.json'
    jobs=[]; evals=[]; finished=set(); last={'local':0.,'school':0.}
    try:
        if done.exists() or state_path.exists(): raise RuntimeError('Chain state already exists')
        if digest(OUT/'criteria.json') != CRITERIA: raise RuntimeError('Frozen criteria hash changed')
        if subprocess.check_output(['git','status','--porcelain','--untracked-files=all'],cwd=SRC,text=True).strip(): raise RuntimeError('Source must be clean')
        commit=subprocess.check_output(['git','rev-parse','HEAD'],cwd=SRC,text=True).strip()
        prepare(commit)
        pending=[(arm,seed,'school' if seed in (101,102) and arm=='futcv' or seed==101 and arm=='histlong' else 'local') for arm in arms for seed in (101,102,103)]
        while pending:
            for item in pending[:]:
                arm,seed,host=item
                if time.monotonic()-last[host]<15 or not resource(host): continue
                b=root(host); stem=f'{b}/jobs/{arm}-s{seed}'
                command='bash '+Q(b+'/src/scripts/futtok/train.sh')+' '+Q(b)+' '+Q(PYS[host])+' '+Q(arm)+' '+str(seed)+' '+('2' if host=='school' else '1')+' '+host
                pid=launch(host,stem,command); jobs.append({'arm':arm,'seed':seed,'host':host,'stem':stem,'pid':pid,'started':time.time()}); pending.remove(item); last[host]=time.monotonic()
                print('training',arm,seed,host,pid,flush=True)
            for job in jobs:
                st=probe(job['host'],job['stem'])
                if st['exit'] not in (None,'0') or st['ident'] and int(st['ident'][0])!=job['pid'] or not st['alive'] and st['exit'] is None and time.time()-job['started']>30:
                    raise RuntimeError('Training failed during launch: '+str(job)+' '+str(st))
            save(state_path,{'status':'LAUNCHING','jobs':jobs,'pending':pending,'commit':commit})
            if pending: time.sleep(5)
        save(state_path,{'status':'TRAINING','jobs':jobs,'commit':commit})
        while True:
            statuses=[probe(j['host'],j['stem']) for j in jobs]
            if any(s['exit'] not in (None,'0') or s['exit'] is None and not s['alive'] and time.time()-j['started']>30 for s,j in zip(statuses,jobs)): raise RuntimeError('Training failed: '+str(statuses))
            if all(s['exit']=='0' for s in statuses): break
            time.sleep(30)
        weights=OUT/'weights'; weights.mkdir(exist_ok=True)
        for job in jobs:
            arm,seed,host=job['arm'],job['seed'],job['host']; run=Path(root(host))/'runs'/f'{arm}-s{seed}'
            if host=='school':
                dst=BASE/'runs'/f'{arm}-s{seed}'; dst.mkdir(parents=True,exist_ok=True)
                subprocess.run(['rsync','-aL','--protect-args','school:'+str(run)+'/result.json','school:'+str(run)+'/manifest.json',str(dst)+'/'],check=True,timeout=300)
                run=dst
            result=json.loads((run/'result.json').read_text()); manifest=json.loads((run/'manifest.json').read_text())
            if result['status']!='COMPLETED' or manifest['status']!='COMPLETED' or result['ppo_episodes']<2995 or result['start']!='converge': raise RuntimeError('Invalid completed training '+str(run))
            ck=result['final_checkpoint']
            if Path(ck).name!=ck: raise RuntimeError('Invalid checkpoint name')
            dst=weights/f'{arm}-s{seed}.zip'
            if host=='school': subprocess.run(['rsync','-aL','--protect-args','school:'+root(host)+f'/runs/{arm}-s{seed}/{ck}',str(dst)],check=True,timeout=300)
            else: dst.symlink_to(run/ck)
        for seed in (101,102,103):
            (weights/f'tsmaxcs-s{seed}.zip').symlink_to(Path('/home/abc/temp/paper4-transformer/p0/E-local/runs')/f'full-tsmaxcs-s{seed}'/'policy-2995.zip')
        call('school','mkdir -p '+Q(REMOTE+'/weights'))
        for arm in ['tsmaxcs']+arms:
            for seed in (101,102,103):
                subprocess.run(['rsync','-aL','--protect-args',str(weights/f'{arm}-s{seed}.zip'),'school:'+REMOTE+f'/weights/{arm}-s{seed}.zip'],check=True,timeout=300)
        tasks=[(arm,seed,scene) for arm in ['tsmaxcs']+arms for seed in (101,102,103) for scene in SCENES]
        while tasks or evals:
            for e in evals[:]:
                st=probe(e['host'],e['stem'])
                if st['exit'] not in (None,'0') or st['exit'] is None and not st['alive'] and time.time()-e['started']>30: raise RuntimeError('Evaluation failed '+str(e)+' '+str(st))
                if st['exit']=='0':
                    if e['host']=='school':
                        dest=OUT/'eval'/f"{e['arm']}-s{e['seed']}"; dest.mkdir(parents=True,exist_ok=True)
                        subprocess.run(['rsync','-aL','--protect-args','school:'+REMOTE+f"/eval/{e['arm']}-s{e['seed']}/{e['scene']}.json",str(dest)+'/'],check=True,timeout=300)
                    finished.add((e['arm'],e['seed'],e['scene'])); evals.remove(e)
            for host in ('school','local'):
                if not tasks or sum(e['host']==host for e in evals)>=2 or time.monotonic()-last[host]<15 or not resource(host): continue
                arm,seed,scene=tasks.pop(0); b=root(host); stem=f'{b}/jobs/eval-{arm}-s{seed}-{scene}'
                target=(str(OUT) if host=='local' else b)+f'/eval/{arm}-s{seed}/{scene}.json'
                checkpoint=(str(weights) if host=='local' else b+'/weights')+f'/{arm}-s{seed}.zip'
                env='export PYTHONPATH='+Q(b+'/src:'+b+'/src/third_party/KinematicRL')+' CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1; '
                cmd='printf "%s %s\\n" "$$" "$(awk \'{print $22}\' /proc/$$/stat)" > '+Q(stem+'.identity')+'; '+env+'nice -n 19 '+Q(PYS[host])+' '+Q(b+'/src/scripts/futtok/evaluate.py')+' --checkpoint '+Q(checkpoint)+' --scene '+Q(scene)+' --output '+Q(target)+'; r=$?; echo "$r" > '+Q(stem+'.exit')+'; exit "$r"'
                pid=launch(host,stem,cmd); evals.append({'arm':arm,'seed':seed,'scene':scene,'host':host,'stem':stem,'pid':pid,'started':time.time()}); last[host]=time.monotonic()
                print('evaluation',arm,seed,scene,host,pid,flush=True)
            save(state_path,{'status':'EVALUATING','jobs':jobs,'evals':evals,'completed':len(finished),'remaining':len(tasks),'commit':commit})
            if tasks or evals: time.sleep(5)
        sys.path.insert(0,str(SRC/'scripts/futtok'))
        from report import make_report
        verdict=make_report(OUT,arms)
        save(done,{'status':'COMPLETED','verdict':verdict,'jobs':jobs,'error':None,'commit':commit})
    except BaseException:
        error=traceback.format_exc(); print(error,flush=True); stop(jobs+evals)
        save(done,{'status':'FAILED','verdict':None,'jobs':jobs,'error':error})
        raise


if __name__=='__main__':
    if sys.argv[1:] == ['--resume-r3']:
        sys.path.insert(0, str(Path(__file__).resolve().parent))
        from futtok_r3 import main as resume
        resume()
        sys.exit(0)
    parser=argparse.ArgumentParser(); parser.add_argument('--arms',nargs='+',choices=['futcv','histlong','futlearn'],required=True)
    args=parser.parse_args()
    if len(set(args.arms))!=len(args.arms): parser.error('Duplicate arms')
    if 'futlearn' in args.arms: parser.error('futlearn supervision is not connected')
    name='-'.join(args.arms)+'-r2'; ticks=Path('/proc/self/stat').read_text().rsplit(')',1)[1].split()[19]
    pidfile=A/f'futtok-chain-{name}.pid'
    with pidfile.open('x') as f: f.write(f'{os.getpid()} {ticks}\n')
    main(args.arms)

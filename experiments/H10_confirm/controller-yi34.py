"""Dispatch once per job. Remote jobs survive SSH disconnects."""
from prepare import R, get, sha, save, check
import json, os, shlex, subprocess, sys, time, traceback
from pathlib import Path
import socket

hosts={'school':'/home/poult/Jasper的文档/paper4/H10-confirm','laptop':'/home/jasper/temp/paper4/H10-confirm'}
hosts['local']=str(R)
caps={'local':8,'school':4}
eval_hosts=['school']
arms=['tsmaxcs','B']
train={f'{a}-s{s}':('laptop' if s==110 else 'school') for s in range(106,111) for a in arms}
train['B-s110']='local'
old=get(R/'inputs.json')
jobs={}
for tag,h in train.items():
    a,s=tag.split('-s')
    jobs['runs-'+tag]=dict(host=h,cmd=['train-yi31.sh' if h=='local' else 'train.sh',h,a,s,'runs'],phase=0,status='PENDING')
for phase,tags,blocks in [(1,train,['new','old']),(2,old,['new'])]:
    for b in blocks:
        for tag in tags:
            k=b+'-'+tag
            jobs[k]=dict(host='school',phase=phase,status='PENDING',tag=tag,cmd=['eval-job.sh',k,tag,b,'results/'+k+'.json'])
assert [sum(j['phase']==i for j in jobs.values()) for i in range(3)]==[10,20,31]

# Resume each training job with its original admission and PID.
previous=get(R/'status.json')['jobs']
assert previous.keys()==jobs.keys()
for key,job in jobs.items():
    prior=previous[key]
    if job['phase']:
        assert prior==dict(job,host="auto")
        job['host']='auto'
    else:
        assert prior['status'] in ('COMPLETED','RUNNING')
        assert prior['host']==job['host'] and prior['cmd']==job['cmd'] and prior['phase']==0
        jobs[key]=prior

def call(cmd):
    return subprocess.check_output(cmd,text=True)
def remote(h,action,*args):
    if h=='local':
        return json.loads(call([sys.executable,'remote.py',action,h,*args]))
    py='../W4-kinematic/jasper_w4_kinematic/bin/python' if h=='school' else '../futtok-r3/venv/bin/python'
    script='remote.py'
    line='cd '+shlex.quote(hosts[h])+' && export OMP_NUM_THREADS=1 && '+shlex.join(['nice','-n','19',py,script,action,h,*args])
    return json.loads(call(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=15',h,line]))
def sync(src,dst):
    return call(['rsync','-a','--protect-args','--rsync-path=env OMP_NUM_THREADS=1 nice -n 19 rsync',str(src),str(dst)])

def record():
    save(R/'status.json.tmp',dict(at=time.strftime('%F %T'),jobs=jobs,eval_hosts=eval_hosts))
    os.replace(R/'status.json.tmp',R/'status.json')
def gate_local():
    while not json.loads(call([sys.executable,'gate.py','local']))['ok']:
        time.sleep(60)
def paired():
    def ids(data):
        return {k:[(r['case_id'],r['scene_seed'],r['initial_state_sha256']) for r in x['rows']]
                for k,x in data.items()}
    new=ids(get(R/'smoke-eval/B-s106.json'))
    old_ids=ids(get(R/'school-initial.json'))
    assert len(new)==5 and len(old_ids)==6 and all(len(x)==20 for x in [*new.values(),*old_ids.values()])
    baseline=get(R/'local-initial.json')
    return (ids(get(R/'local-new.json'))==new and
            all(old_ids[k]==[(i,1000+i,h) for i,h in enumerate(baseline[k][:20])] for k in old_ids)
            and ids(get(R/'local-yi31-smoke.json'))=={'circle_r5_h8':new['circle_r5_h8']})

def command(j,h):
    cmd=j['cmd']
    if not j['phase'] or h=='school': return cmd
    assert h=='local'
    script='run-eval.sh'
    return ['eval-job-yi31.sh',cmd[1],script,h,*cmd[2:]]

def run_phase(i):
    global last
    group={k:j for k,j in jobs.items() if j['phase']==i}
    while True:
        for h in hosts:
            active=[k for k,j in group.items() if j['host']==h and j['status']=='RUNNING']
            if not active: continue
            try:
                states=remote(h,'status',*active)
            except subprocess.CalledProcessError as e:
                print(h,'status read failed',e.returncode,flush=True)
                continue
            for k,st in states.items():
                group[k]['status']=st
                if st!='RUNNING': print(time.ctime(),k,st,flush=True)
        record()
        failed=[k for k,j in group.items() if j['status'] in ('FAILED','LOST')]
        if failed:
            if not any(j['status']=='RUNNING' for j in group.values()):
                raise RuntimeError('Failed jobs: '+str(failed))
            time.sleep(60)
            continue
        if all(j['status']=='COMPLETED' for j in group.values()): return
        launched=False
        for h in (eval_hosts if i else ['local']):
            cap=caps[h]
            subset={k:j for k,j in group.items() if j['host']==h}
            todo=[k for k,j in group.items() if j['status']=='PENDING' and j['host'] in ('auto',h)]
            if not todo or sum(j['status']=='RUNNING' for j in subset.values())>=cap: continue
            k=todo[0]; j=group[k]
            time.sleep(max(0,15-(time.monotonic()-last)))
            cmd=command(j,h)
            gate=remote(h,'start',k,*cmd)
            print(time.ctime(),k,gate,flush=True)
            j['admission']=gate
            if gate['ok']:
                last=time.monotonic()
                j.update(host=h,cmd=cmd,status='RUNNING',started=time.strftime('%F %T'))
                launched=True
                record()
        if not launched: time.sleep(60)
        else: time.sleep(15)

def collect(i):
    for h,d in hosts.items():
        if h=='local' or not any(j['phase']==i and j['host']==h for j in jobs.values()): continue
        sub='runs' if not i else 'results'
        sync(f'{h}:{d}/{sub}/',R/sub)
        sync(f'{h}:{d}/logs/',R/'logs'/h)

def preflight():
    assert not (R/'DONE.json').exists()
    call(['sha256sum','-c','freeze.sha256'])
    call(['sha256sum','-c','yi31.sha256'])
    for h in ('school','laptop'):
        assert remote(h,'preflight')['verified']
    assert json.loads(call([sys.executable,'remote.py','preflight','school']))['verified']
    assert paired()
    eval_hosts.insert(0,'local')

def execute():
    global last
    last=time.monotonic()
    record()
    run_phase(0)
    collect(0)
    trained={}
    for tag,h in train.items():
        a,s=tag.split('-s')
        p=R/'runs'/tag
        ck=check(p,a,int(s))
        m=get(p/'manifest.json')
        r=get(p/'result.json')
        assert m['machine']==h and r['updates_sha256']==sha(p/'ppo-updates.jsonl')
        assert r['demonstration_sha256']==sha(p/'expert_ilqr.npz') and r['cases_sha256']==sha(p/'cases.json')
        assert 2995<=r['ppo_episodes']<=3000
        assert r['contract']==get(R/'reference.json')[a]
        import math
        updates=[json.loads(x) for x in (p/'ppo-updates.jsonl').read_text().splitlines()]
        assert updates[-1]['updates']==r['ppo_updates'] and all(math.isfinite(v) for u in updates for v in u.values())
        assert r['curve'][-1]['actual_episodes']==r['ppo_episodes']
        trained[tag]=dict(sha=sha(ck),host=h,ck=str(ck))
        (R/'weights'/f'{tag}.zip').symlink_to(ck)
        sync(ck,'school:'+hosts['school']+'/weights/'+tag+'.zip')
    save(R/'trained.json',trained)
    for j in jobs.values():
        if j['phase']:
            t=j['tag']
            digest=(trained if t in trained else old)[t]['sha']
            if digest: j['cmd'] += ['weights/'+t+'.zip',digest]
    for phase in [1,2]:
        run_phase(phase)
        collect(phase)
        gate_local()
        call([sys.executable,'verify.py',str(phase)])
    gate_local()
    from report import summarize
    return summarize()

if __name__=='__main__':
    os.chdir(R)
    pid=os.getpid()
    sid=os.getsid(0)
    assert pid==sid and sid!=int(sys.argv[1])
    identity=dict(pid=pid,starttime=int(Path('/proc/self/stat').read_text().rsplit(')',1)[1].split()[19]),sid=sid)
    assert os.environ['OMP_NUM_THREADS']=='1' and os.getpriority(os.PRIO_PROCESS,0)==19
    preflight()
    with socket.socket(fileno=int(sys.argv[2])) as sock:
        sock.sendall(json.dumps(identity).encode())
        assert sock.recv(16)==b'activate'
        assert get(R/'chain.pid')==identity and get(R/'status.json')['jobs']==jobs
        record()
        print(time.ctime(),'yi34 active',identity,eval_hosts,flush=True)
        sock.sendall(b'active')
    try:
        passed=execute()
        done=dict(status='COMPLETED',passed=passed,jobs=jobs)
    except BaseException as e:
        error=traceback.format_exc()
        if isinstance(e,subprocess.CalledProcessError): error+='\n'+str(e.output)[-2500:]
        print(error,flush=True)
        done=dict(status='PARTIAL' if any(j['status']=='COMPLETED' for j in jobs.values()) else 'FAILED',traceback=error,jobs=jobs)
        for j in jobs.values():
            if j['status']=='PENDING': j['status']='NOT_RUN'
        for h,d in hosts.items():
            if h=='local': continue
            try: sync(f'{h}:{d}/logs/',R/'logs'/h)
            except Exception: print(traceback.format_exc(),flush=True)
        for name,value in [('summary.md','确认组未完整通过核验，未作科学裁决。各项状态及错误见 DONE.json。\n'),('verdict.json',json.dumps(dict(status='INCONCLUSIVE',passed=None))+'\n')]:
            if not (R/name).exists(): (R/name).write_text(value)
    save(R/'DONE.json.tmp',done)
    os.replace(R/'DONE.json.tmp',R/'DONE.json')

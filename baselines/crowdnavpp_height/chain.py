import json, os, subprocess, sys, time, traceback
from pathlib import Path
from protocol import ROOT, ARMS, SEEDS, gate, save, sha

def identity(pid):
    s=Path(f'/proc/{pid}/stat').read_text().rsplit(')',1)[1].split()
    assert s[0] not in ('Z','X') and int(s[3])==pid and int(s[16])==19
    return dict(pid=pid,starttime=int(s[19]),sid=int(s[3]))

def resources():
    load=os.getloadavg()[0]
    mem=int(Path('/proc/meminfo').read_text().split('MemAvailable:')[1].split()[0])/1048576
    gpu=int(subprocess.check_output(['nvidia-smi','--query-gpu=memory.used','--format=csv,noheader,nounits']))
    return dict(load=load,mem_GiB=mem,gpu_MiB=gpu,ok=load<=11.5 and mem>=6 and gpu<=9728)

def verify():
    for line in (ROOT/'freeze.sha256').read_text().splitlines():
        expected,name=line.split('  ',1)
        assert sha(ROOT/name)==expected,name
    assert os.environ['OMP_NUM_THREADS']=='1'

def execute(jobs):
    verify()
    live={}
    last=time.monotonic()
    while True:
        for tag,p in list(live.items()):
            rc=p.poll()
            if rc is None: continue
            del live[tag]
            status='COMPLETED' if rc==0 else 'PAUSED_H10' if rc==42 else 'FAILED'
            jobs[tag].update(status=status,rc=rc,end=time.time())
            if status=='FAILED':
                with (ROOT/'logs'/f'{tag}.log').open('rb') as f:
                    f.seek(max(0,os.fstat(f.fileno()).st_size-5000))
                    jobs[tag]['traceback']=f.read().decode(errors='replace')
            print(tag,status,flush=True)
        if not gate() or any(v['status']=='PAUSED_H10' for v in jobs.values()):
            for v in jobs.values():
                if v['status']=='PENDING': v['status']='PAUSED_H10'
        pending=[k for k,v in jobs.items() if v['status']=='PENDING']
        if not pending and not live: break
        if pending and len(live)<5 and time.monotonic()-last>=15:
            admission=resources()
            if admission['ok'] and gate():
                tag=pending[0]
                j=jobs[tag]
                verify()
                cmd=['nohup','nice','-n','19','bash','run.sh','worker','formal','runs',j['arm'],str(j['seed'])]
                with (ROOT/'logs'/f'{tag}.log').open('x') as f:
                    proc=subprocess.Popen(cmd,start_new_session=True,stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT)
                live[tag]=proc
                last=time.monotonic()
                j.update(status='RUNNING',start=time.time(),identity=identity(proc.pid),admission=admission)
                print(tag,j,flush=True)
            else: print('admission deferred',admission,flush=True)
        time.sleep(15)
    if any(j['status']=='FAILED' for j in jobs.values()):
        raise RuntimeError('Worker failure. See jobs and logs.')
    if not gate() or any(j['status']!='COMPLETED' for j in jobs.values()): return 'PARTIAL'
    verify()
    from report import summarize
    summarize()
    return 'COMPLETED'

if __name__=='__main__':
    os.chdir(ROOT)
    me=identity(os.getpid())
    assert me['sid']!=int(sys.argv[1]) and not (ROOT/'DONE.json').exists()
    jobs={f'{a}-s{s}':dict(arm=a,seed=s,status='PENDING') for group in (ARMS[:2],ARMS[2:]) for s in SEEDS for a in group}
    done=dict(jobs=jobs,H2INT='no public implementation',machine='local')
    try:
        verify()
        save(ROOT/'chain.pid',me)
        print('chain ready',me,flush=True)
        os.write(int(sys.argv[2]),json.dumps(me).encode())
        os.close(int(sys.argv[2]))
        done['status']=execute(jobs)
        if done['status']=='PARTIAL': done['reason']='H10 paused or inconclusive'
    except BaseException:
        done.update(status='FAILED',traceback=traceback.format_exc())
        print(done['traceback'],flush=True)
    save(ROOT/'DONE.json.tmp',done)
    os.replace(ROOT/'DONE.json.tmp',ROOT/'DONE.json')

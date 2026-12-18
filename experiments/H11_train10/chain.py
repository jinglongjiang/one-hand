"""One local E4/E5 queue. H10 admission and verdict have priority."""
import os,signal,time,traceback
from report import *
H=P/'H10/confirm'
gatefile=H/'gate.py'
def save(p,obj):
    tmp=p.with_suffix(p.suffix+'.tmp')
    with tmp.open('x') as f:json.dump(obj,f,indent=2,allow_nan=False)
    tmp.replace(p)

def identity(pid):
    fields=Path(f'/proc/{pid}/stat').read_text().rsplit(')',1)[1].split()
    assert fields[0] not in ('Z','X')
    return dict(pid=pid,starttime=int(fields[19]),sid=int(fields[3]))

def confirm():
    if (H/'verdict.json').exists():
        try:passed=load(H/'verdict.json').get('passed')
        except json.JSONDecodeError:return 'WAIT'
        if passed is not True:return 'STOP'
    if (H/'DONE.json').exists():
        d=load(H/'DONE.json')
        return 'PASS' if d['status']=='COMPLETED' and d.get('passed') is True else 'STOP'
    if not (H/'chain.pid').exists():return 'WAIT'
    try:
        pid=load(H/'chain.pid')
        if identity(pid['pid'])!=pid:return 'WAIT'
    except (FileNotFoundError,ValueError,AssertionError):return 'WAIT'
    jobs=load(H/'status.json')['jobs']
    if any(j['phase']==0 and j['status']!='COMPLETED' for j in jobs.values()):return 'TRAIN'
    return 'EVAL'

def gate():
    return json.loads(sp.check_output([sys.executable,gatefile,'local']))

def verify():
    sp.run(['sha256sum','--quiet','-c','freeze.sha256'],check=True,cwd=R)
    assert spec['prereg'] in (P/'H/paper4-q1-plan.md').read_text()
    for src,rev in [(source(a),spec['revisions'][a]) for a in arms]+[(R/'eval-src',spec['evaluation'])]:
        assert git(src,'rev-parse','HEAD')==rev and not git(src,'status','--porcelain','--untracked-files=all')
    assert spec['seeds']==list(range(101,106)) and spec['bootstrap']==10000 and spec['rng']==20261216
    assert [s[2] for s in spec['scale']]==[15,20,25,30]
    assert '640 smoke outcomes paired' in (R/'smoke-check.log').read_text()
    assert 'all 500 x 30 feasible' in (R/'geometry-proof.log').read_text()
    assert len((R/'probe.log').read_text().splitlines())==44

def tasks():
    return {f'{a}-s{s}':dict(arm=a,seed=s,train='PENDING',eval='PENDING') for s in spec['seeds'] for a in arms}

def run():
    jobs=tasks()
    live={}
    finished=set()
    last=time.monotonic()
    def record():
        save(R/'status.json',dict(at=time.strftime('%F %T'),h10=phase,admission=g,jobs=jobs))
    def subset(root):
        return {k:j for k,j in jobs.items() if arms[j['arm']][0]==root}
    def pause():
        for k,(p,stage) in live.items():
            if p.poll() is None and p.pid==jobs[k].get(stage+'_pid',{}).get('pid'):
                p.send_signal(signal.SIGSTOP)
                jobs[k][stage]='PAUSED'
    def launch(k,j,stage):
        a,s=j['arm'],j['seed']
        src=source(a) if stage=='train' else R/'eval-src'
        cmd=([sys.executable,'-m','p4.prototypes.kinematic_handoff.independent',*args(a,s)] if stage=='train' else evalcmd(a,s,False))
        out=arms[a][0]/'runs'
        assert not (out/(k if stage=='train' else k+'.json')).exists()
        admission=gate()
        if not admission['ok'] or confirm()!=phase:return False
        with (out/f'{k}-{stage}.log').open('x') as f:
            p=sp.Popen(['nohup','nice','-n','19',*cmd],cwd=src,env=dict(os.environ,**env_for(src)),
                       start_new_session=True,stdin=sp.DEVNULL,stdout=f,stderr=sp.STDOUT)
        live[k]=(p,stage)
        j[stage]='RUNNING'
        j[stage+'_pid']=identity(p.pid)
        assert j[stage+'_pid']['sid']==p.pid
        j[stage+'_gate']=admission
        j[stage+'_at']=time.strftime('%F %T')
        print(time.ctime(),k,stage,j[stage+'_pid'],admission,flush=True)
        return True
    phase='WAIT';g=None
    try:
        verify()
        for root in (R,E):
            assert not (root/'DONE.json').exists()
            (root/'runs').mkdir()
        assert len(jobs)==20
        phase=confirm()
        g=gate()
        if phase=='STOP':raise InterruptedError('H10 not passed. E4/E5 paused.')
        record()
        print(time.ctime(),'ready',ident,phase,g,flush=True)
        assert load(R/'chain.pid')==ident
        while len(finished)<2:
            phase=confirm()
            if phase=='STOP':raise InterruptedError('H10 not passed. E4/E5 paused.')
            for k,(p,stage) in list(live.items()):
                rc=p.poll()
                if rc is None:continue
                del live[k]
                j=jobs[k]
                j[stage]='FAILED'
                if rc:raise RuntimeError(f'{k} {stage} exit {rc}, see {k}-{stage}.log')
                if stage=='train':trained(j['arm'],j['seed'],False)
                else:validate(j['arm'],j['seed'],False,{})
                j[stage]='COMPLETED'
                record()
            for root in (R,E):
                sub=subset(root)
                if root in finished or not all(j['eval']=='COMPLETED' for j in sub.values()):continue
                if phase!='PASS' or not gate()['ok']:continue
                hashes=summary(root)
                save(root/'DONE.json',dict(status='COMPLETED',jobs=sub,files=hashes,protocol_sha256=sha(R/'protocol.json')))
                finished.add(root)
            if len(finished)==2:break
            cap={'WAIT':0,'EVAL':0,'TRAIN':2,'PASS':5}[phase]
            if len(live)<cap and time.monotonic()-last>=15:
                g=gate()
                if g['ok'] and g['load']<=(9.5 if phase=='TRAIN' else 11.5):
                    for k,j in jobs.items():
                        if k in live or j['eval']=='COMPLETED':continue
                        stage='eval' if j['train']=='COMPLETED' else 'train'
                        if launch(k,j,stage):last=time.monotonic()
                        break
            record()
            time.sleep(5)
    except BaseException as exc:
        error=traceback.format_exc()
        print(error,flush=True)
        pause()
        record()
        for root in (R,E):
            if root in finished:continue
            sub=subset(root)
            partial=isinstance(exc,InterruptedError) or any(j['train'] in ('COMPLETED','PAUSED') for j in sub.values())
            if not (root/'summary.md').exists():
                (root/'summary.md').write_text('实验暂停或数据不完整，未作科学裁决。各项状态和错误见 DONE.json。\n')
            if root==R and not (R/'verdict.json').exists():save(R/'verdict.json',dict(status='INCONCLUSIVE',passed=None))
            save(root/'DONE.json',dict(status='PARTIAL' if partial else 'FAILED',traceback=error,jobs=sub))
        raise

if __name__=='__main__':
    ident=identity(os.getpid())
    assert ident['pid']==ident['sid']!=int(sys.argv[1]) and os.getpriority(os.PRIO_PROCESS,0)==19
    assert load(R/'chain.pid')==ident
    run()

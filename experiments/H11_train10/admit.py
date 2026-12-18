"""Idle Linux admission script. exec preserves the PID, session and start ticks."""
import os,sys,json,time,subprocess,traceback
from pathlib import Path
root=Path(__file__).resolve().parent
h=root.parents[1]/'H10/confirm'
pid=os.getpid()
ident=dict(pid=pid,starttime=int(Path('/proc/self/stat').read_text().rsplit(')',1)[1].split()[19]),sid=os.getsid(0))
assert pid==ident['sid']!=int(sys.argv[1]) and os.getpriority(os.PRIO_PROCESS,0)==19
assert os.environ['OMP_NUM_THREADS']=='1'
with open('chain.pid','x') as f:json.dump(ident,f)
try:
    control=json.loads((root/'protocol.json').read_text())
    jobs={f'{a}-s{s}':dict(arm=a,seed=s,train='PENDING',eval='PENDING') for s in control['seeds'] for a in control['revisions']}
    assert len(jobs)==20
    first=True
    while True:
        gate=json.loads(subprocess.check_output([sys.executable,h/'gate.py','local']))
        current='WAIT'
        if (h/'chain.pid').exists():current='ACTIVE'
        for name in ['verdict.json','DONE.json']:
            if (h/name).exists():
                try:passed=json.loads((h/name).read_text()).get('passed')
                except json.JSONDecodeError:continue
                if passed is not True:current='STOP';break
                if name=='DONE.json':current='PASS'
        state=dict(at=time.strftime('%F %T'),h10=current,admission=gate,jobs=jobs,stage='WAIT_ADMISSION')
        Path('status.json.tmp').write_text(json.dumps(state,indent=2))
        os.replace('status.json.tmp','status.json')
        if first:
            print('Linux admission ready',ident,gate,current,flush=True)
            with os.fdopen(int(sys.argv[2]),'w') as pipe:json.dump(ident,pipe)
            first=False
        if current=='STOP':raise InterruptedError('H10 not passed')
        if gate['ok'] and current!='WAIT':
            os.execv(sys.executable,[sys.executable,'-B','chain.py',sys.argv[1]])
        time.sleep(15)
except BaseException as exc:
    error=traceback.format_exc()
    for dest in (root,root.parent/'cssens'):
        sub={k:j for k,j in jobs.items() if (j['arm'] in ('B','TrackMax'))==(dest==root)}
        with (dest/'DONE.json').open('x') as f:json.dump(dict(status='PARTIAL' if isinstance(exc,InterruptedError) else 'FAILED',jobs=sub,traceback=error),f)
        (dest/'summary.md').write_text('准入阶段停止，未派发训练。详见 DONE.json。\n')
    (root/'verdict.json').write_text(json.dumps(dict(status='INCONCLUSIVE',passed=None)))
    raise

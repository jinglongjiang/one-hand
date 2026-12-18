"""One atomic dispatch or an identity-checked status read on the target."""
import json, os, subprocess, sys
from pathlib import Path
action,host,*args=sys.argv[1:]
def state(key):
    base=Path('logs')/key
    end=base.with_suffix('.exit')
    if end.is_file():
        return 'COMPLETED' if end.read_text().strip()=='0' else 'FAILED'
    identity=json.loads(base.with_suffix('.pid').read_text())
    try:
        fields=Path('/proc/{}/stat'.format(identity['pid'])).read_text().rsplit(')',1)[1].split()
        if fields[0]!='Z' and int(fields[19])==identity['starttime'] and int(fields[3])==identity['sid']==identity['pid']:
            return 'RUNNING'
    except FileNotFoundError:
        pass
    return state(key) if end.is_file() else 'LOST'

if action=='preflight':
    subprocess.run(['sha256sum','--quiet','-c',host+'.sha256'],check=True)
    for arm,rev in [('tsmaxcs','c64a5ca66cfd856996b87d7ecca0ad6b91a822d4'),('B','dcbf59ea08bafca35fb61b097e71415d3ad561ce')]:
        git=['git','-C','train-'+arm]
        assert subprocess.check_output(git+['rev-parse','HEAD'],text=True).strip()==rev
        assert not subprocess.check_output(git+['status','--porcelain','--untracked-files=all'])
    print(json.dumps(dict(verified=True)))
elif action=='status':
    print(json.dumps({k:state(k) for k in args}))
else:
    assert action=='start'
    key,*cmd=args
    gate=json.loads(subprocess.check_output([sys.executable,'gate.py',host]))
    if gate['ok']:
        log=Path('logs')/key
        assert not log.with_suffix('.pid').exists() and not log.with_suffix('.exit').exists()
        with log.with_suffix('.log').open('x') as f:
            p=subprocess.Popen(['setsid','nohup','nice','-n','19','bash',*cmd],
                stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT)
        gate['pid']=p.pid
    print(json.dumps(gate))

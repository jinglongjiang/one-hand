from pathlib import Path
import json,hashlib,subprocess as sp,shutil,difflib
R=Path(__file__).resolve().parent
P=R.parents[1]
E=R.parent/'cssens'
K=Path('p4/prototypes/kinematic_handoff')
SIM=Path('third_party/KinematicRL/configs/sim_benchmark.yaml')
arms={'TrackMax':(R,10,1),'B':(R,10,1),'half':(E,5,.5),'large':(E,5,1.5)}
def load(p):return json.loads(p.read_text())
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def old(a,s):return P/(f'B/results-full/runs/full-s{s}' if a=='B' else f'E-local/runs/full-tsmaxcs-s{s}')
def git(src,*args):return sp.check_output(['git','-C',src,*args],text=True).strip()
def source(a):return arms[a][0]/('src-'+a)
def args(a,s,smoke=False):
    cmd=load(old(a,s)/'manifest.json')['command'][1:]
    assert cmd==['--config','configs/p0-b-independent.yaml','--output',cmd[3],'--seed',str(s),'--machine',cmd[7]]+([] if a=='B' else ['--pooling','max','--order','ts','--start','converge'])
    cmd[3]=str(arms[a][0]/('smoke' if smoke else 'runs')/f'{a}-s{s}')
    cmd[7]='local'
    if smoke:cmd[1]='configs/p0-b-independent-smoke.yaml'
    return cmd
def build(a):
    root,n,f=arms[a]
    src=source(a)
    repo=P/('B/results-full/src-6e74db1' if a=='B' else 'E-local/src-c64a5ca')
    rev=load(old(a,101)/'manifest.json')['git_hash']
    sp.run(['git','clone','--no-local','--quiet','--no-checkout',repo,src],check=True)
    git(src,'checkout','--quiet','--detach',rev)
    backup=root/'backup'/a
    def change(file,*pairs):
        path=src/file
        (backup/file).parent.mkdir(exist_ok=True,parents=True)
        shutil.copy2(path,backup/file)
        b=path.read_bytes()
        for x,y,count in pairs:
            assert b.count(x.encode())==count,(file,x)
            b=b.replace(x.encode(),y.encode())
        path.write_bytes(b)
    if n==10:
        change(SIM,('max_human_num: 5','max_human_num: 10',1),('!!python/list [5]','!!python/list [10]',1))
        for name in ['diagnostic','independent']:
            change(K/(name+'.py'),('max_human_num=5)','max_human_num=10)',1 if name=='independent' else (src/K/'diagnostic.py').read_text().count('max_human_num=5)')))
        checks=[('["human_range"] == [5]','["human_range"] == [10]',1),('["max_human_num"] == 5','["max_human_num"] == 10',1)]
        change(K/'env.py',*checks)
        change(K/'validation.py',*checks,('(132,)','(232,)',2),('len(env.unwrapped.humans) != 5','len(env.unwrapped.humans) != 10',1))
    else:
        change(K/'env.py',('np.random.uniform(-2., 2.)',f'np.random.uniform(-{2*f}, {2*f})',1),
               ('radius = np.clip(human.v_pref * arrival, 2., 6.)',f'radius = {f} * np.clip(human.v_pref * arrival, 2., 6.)',1))
    print(a,rev,git(src,'diff','--unified=1'))
    git(src,'-c','user.name=H11','-c','user.email=H11@localhost','commit','-qam',f'{a} training scene only')
    assert not git(src,'status','--porcelain')
    for s in range(101,106):
        p=old(a,s)
        m=load(p/'manifest.json')
        assert m['git_hash']==rev and m['seed']==s and m['status']=='COMPLETED'
        assert sha(p/'manifest.json')==load(p/'completion.json')['manifest_sha256'] and sha(p/'result.json')==m['result_sha256']
        assert all(sha(backup/k if (backup/k).exists() else src/k)==v['sha256'] for k,v in m['configurations'].items())
        c=args(a,s)
        print(a,s,' '.join(c))
        print('\n'.join(difflib.unified_diff(m['command'][1:],c,fromfile='formal',tofile='H11',lineterm='')))
if __name__=='__main__':
    for a in arms:build(a)

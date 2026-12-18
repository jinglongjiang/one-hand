import ast, difflib, hashlib, json, subprocess, shutil
from pathlib import Path
R=Path(__file__).resolve().parent
P=R.parents[1]
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def get(p): return json.loads(p.read_text())
def save(p,x): p.write_text(json.dumps(x,indent=2)+'\n')
def cli(a,s,smoke=False):
    return ['--config','configs/p0-b-independent'+('-smoke' if smoke else '')+'.yaml','--seed',str(s)]+(['--pooling','max','--order','ts','--start','converge'] if a=='tsmaxcs' else [])
def norm(cmd):
    assert cmd[0].endswith('/kinematic_handoff/independent.py') and cmd[3]=='--output' and cmd[7]=='--machine'
    return cmd[1:3]+cmd[5:7]+cmd[9:]
def check(p,a,s,smoke=False):
    c,m,r=[get(p/f'{k}.json') for k in ('completion','manifest','result')]
    assert c['state']==m['status']==r['status']=='COMPLETED' and c['exit_code']==m['exit_code']==0
    assert c['manifest_sha256']==sha(p/'manifest.json') and m['result_sha256']==sha(p/'result.json')
    assert m['seed']==r['seed']==s and norm(m['command'])==cli(a,s,smoke)
    assert r['il_case_base']==s*1000000+10000 and r['ppo_case_base']==s*1000000+20000
    assert r['ppo_updates']>0 and r['ppo_episodes'] >= (25 if smoke else 2995)
    assert r['contract']['target']==(30 if smoke else 3000)
    assert r['curve'][-1]['checkpoint']==r['final_checkpoint']
    ck=p/r['final_checkpoint']
    assert sha(ck)==r['curve'][-1]['checkpoint_sha256']
    src=R/f'train-{a}'
    assert subprocess.check_output(['git','rev-parse','HEAD'],cwd=src,text=True).strip()==m['git_hash']
    assert all(sha(src/k)==v['sha256'] for k,v in m['configurations'].items())
    print(a,s,m['git_hash'][:8],r['ppo_episodes'],r['ppo_updates'],ck.name,sha(ck))
    return ck
if __name__=='__main__':
    old=ast.literal_eval(next(x.value for x in ast.parse((P/'H7/sat6000/src/p4/evaluation.py').read_text()).body if isinstance(x,ast.Assign) and x.targets[0].id=='SCENES'))
    new=[('circle_r5_h8','circle_crossing',8,5,10),('circle_r7_h15','circle_crossing',15,7,10),
         ('square_w12_h15','square_crossing',15,4,12),('square_w8_h12','square_crossing',12,4,8),('mixed_r5_w12_h10','mixed',10,5,12)]
    plan=(P/'H/paper4-q1-plan.md').read_text().split('## 12-18 05:25 独立确认组预登记')[1]
    save(R/'protocol.json',dict(old=old,new=new,first=2000,episodes=500,bootstrap=10000,rng=20261216,prereg=plan))
    for a,path in [('tsmaxcs','E-local/runs/full-tsmaxcs-s'),('B','B/results-full/runs/full-s')]:
        for s in range(101,106):
            p=P/(path+str(s))
            check(p,a,s)
            cmd=norm(get(p/'manifest.json')['command'])
            print(' '.join(cmd))
            print('\n'.join(difflib.unified_diff(cmd,cli(a,s+5),fromfile=str(s),tofile=str(s+5),lineterm='')))
    local={}
    for name,*_ in old:
        base=P/f'E-local/runs/full-tsmaxcs-s101-eval/ppo/{name}/0-500'
        assert sha(base/'cases.jsonl')==get(base/'completion.json')['sha256']['cases.jsonl']
        local[name]=[json.loads(x)['initial_state_sha256'] for x in (base/'cases.jsonl').read_text().splitlines()]
        assert len(local[name])==500
    save(R/'local-initial.json',local)

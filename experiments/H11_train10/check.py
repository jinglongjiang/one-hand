from prepare import *
import math,sys
import numpy as np

def trained(a,s,smoke):
    src=source(a)
    cmd=args(a,s,smoke)
    path=Path(cmd[3])
    m,c,r=[load(path/(k+'.json')) for k in ('manifest','completion','result')]
    assert m['status']==c['state']==r['status']=='COMPLETED' and m['exit_code']==c['exit_code']==0
    assert m['seed']==r['seed']==s and m['command'][1:]==cmd and m['machine']=='local'
    assert m['git_hash']==git(src,'rev-parse','HEAD')==spec['revisions'][a]
    assert c['manifest_sha256']==sha(path/'manifest.json') and m['result_sha256']==sha(path/'result.json')
    assert all(sha(src/k)==v['sha256'] for k,v in m['configurations'].items())
    assert r['il_case_base']==s*1000000+10000 and r['ppo_case_base']==s*1000000+20000
    assert r['contract']==spec['smoke' if smoke else 'full']
    if a!='B':assert [r[k] for k in ('pooling','order','repr','start')]==['max','ts','world','converge']
    assert len(r['selection'])==9 and r['ppo_updates']>0
    assert (30<=r['ppo_episodes']<=35 if smoke else 2995<=r['ppo_episodes']<=3000)
    assert r['curve'][-1]['actual_episodes']==r['ppo_episodes'] and r['curve'][-1]['checkpoint']==r['final_checkpoint']
    for name,key in [('ppo-updates.jsonl','updates'),('expert_ilqr.npz','demonstration'),('cases.json','cases')]:
        assert r[key+'_sha256']==sha(path/name)
    updates=[json.loads(l) for l in (path/'ppo-updates.jsonl').read_text().splitlines()]
    assert updates[-1]['updates']==r['ppo_updates'] and all(math.isfinite(v) for row in updates for v in row.values())
    ck=path/r['final_checkpoint']
    assert sha(ck)==r['curve'][-1]['checkpoint_sha256']
    print(a,s,r['ppo_episodes'],r['ppo_updates'],ck.name,sha(ck),flush=True)
    return ck

def env_for(src):
    return dict(PYTHONPATH=f'{src}:{src}/third_party/KinematicRL',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',
                OPENBLAS_NUM_THREADS='1',CUDA_VISIBLE_DEVICES='',PYTHONDONTWRITEBYTECODE='1',
                NPY_DISABLE_CPU_FEATURES='AVX512F AVX512CD AVX512_SKX AVX512_CLX AVX512_CNL AVX512_ICL',
                OPENBLAS_CORETYPE='Haswell',ATEN_CPU_CAPABILITY='avx2',MKL_ENABLE_INSTRUCTIONS='AVX2')

def evalcmd(a,s,smoke):
    ck=trained(a,s,smoke)
    out=ck.parent.parent/f'{a}-s{s}.json'
    return [sys.executable,str(R/'evaluate.py'),a,str(s),str(ck),sha(ck),str(out),'smoke' if smoke else 'formal']

spec=load(R/'protocol.json')
if __name__=='__main__':
    import os
    cmd=evalcmd(sys.argv[1],101,True)
    os.execve(cmd[0],cmd,dict(os.environ,**env_for(R/'eval-src')))

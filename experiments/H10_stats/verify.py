from archive import *
import pandas as pd
rows=read(Path('intervals.json'))
D=dict(np.load('paired.npz'))
rng=np.random.default_rng(20261216)
si=rng.integers(0,5,(10000,5))
ci=rng.integers(0,500,(10000,500))
tests=[r for r in rows if r['flip'] or r['group']=='直接差' and r['metric']=='成功' or r['group']=='主表' and r['b']=='B' and r['metric']=='成功']
# Independent implementation: directly index each seed x case pair.
for r in tests:
    a,b=D[r['a']],D[r['b']]
    k=0 if r['metric']=='成功' else 5
    def values(x):return x[1:,:,:,0] if k==0 else (x[1:,:,:,5]==3)*1.
    x=(values(a)-values(b)).sum(0)
    draws=np.concatenate([x[si[j:j+200,:,None],ci[j:j+200,None,:]].sum((1,2)) for j in range(0,10000,200)])
    np.testing.assert_allclose(np.percentile(draws*100/12500,[2.5,97.5]),r['grouped'][1:],atol=1e-10)
assert len(tests)==6
ev=read(Path('events.json'));rr=[json.loads(l) for l in Path('replay.jsonl').read_text().splitlines()]
key=lambda x:(x['arm'],x['seed'],x['scene'],x['case'])
assert sorted(map(key,rr))==sorted(map(key,ev)) and len(set(map(key,rr)))==290
assert all(x['original_error']==0 and x['steps']==x['aligned_steps']==100 and x['outcome']==x['aligned']=='Timeout' for x in rr)
q=pd.read_csv('deletion.csv.gz');orig=pd.read_csv(P/'H7/theory/check.csv')
cols=['dataset','model','seed','N','source','scene','case']
assert len(q)==124000 and not q.duplicated(cols+['kind']).any()
u=q[q.kind=='target'].set_index(cols).sort_index();v=orig.set_index(cols).sort_index()
assert u.index.equals(v.index)
for m in ['agg_diff','feat_diff']:
    print(m,'max abs difference',abs(u[m]-v[m]).max())
    np.testing.assert_allclose(u[m],v[m],atol=2e-5,rtol=1e-5)
np.testing.assert_array_equal(u.person,v.person.fillna(0))
q1=q[q.kind=='random']
assert q1.groupby(['source','scene','N','case']).person.nunique().eq(1).all()
assert len(pd.read_csv('budget.csv'))==80
old=read(P/'H7/latency/results.json')['meta']['weights_sha256']['pss']
assert sha(P/'H7/latency/weights/pss.zip')==old==json.loads((P/'H6/auto-chain/results/pss-s101-eval/ppo/circle_r4_h5/0-500/cases.jsonl').open().readline())['checkpoint_sha256']
assert len(rows)==150 and sum(r['flip'] for r in rows)==1
print('validated',len(rows),len(tests),len(rr),len(q))

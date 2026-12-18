from check import *
names=['ReachGoal','Collision','Timeout']

def bootstrap(d):
    assert d.shape[1:]==(5,500) and len(d) in (3,5)
    rng=np.random.default_rng(spec['rng'])
    n=spec['bootstrap']
    seeds=rng.integers(0,5,(n,5))
    cases=rng.integers(0,500,(n,500))
    sums=d.sum(axis=0)
    values=np.empty(n)
    for j in range(0,n,100):
        values[j:j+100]=sums[seeds[j:j+100,:,None],cases[j:j+100,None,:]].mean((1,2))/len(d)
    return np.percentile(values*100,[2.5,97.5]).tolist()

def validate(a,s,smoke,paired):
    ck=trained(a,s,smoke)
    file=ck.parent.parent/f'{a}-s{s}.json'
    data=load(file)
    scenes=spec['six']+(spec['scale'] if arms[a][1]==10 else [])
    assert list(data)==[x[0] for x in scenes]
    n=20 if smoke else 500
    results=[]
    for scene in scenes:
        k=scene[0]
        block=data[k]
        assert block['scene']==scene and block['observed']==scene[2:] and block['visible'] is False
        assert block['arm']==a and block['seed']==s and block['checkpoint_sha256']==sha(ck)
        rows=block['rows']
        assert len(rows)==n
        for i,r in enumerate(rows):
            assert r['case_id']==i and r['scene_seed']==1000+i and r['outcome'] in names
            assert 0<r['time']<=25 and len(bytes.fromhex(r['initial_state_sha256']))==32
        ids=[r['initial_state_sha256'] for r in rows]
        assert len(set(ids))==n and paired.setdefault(k,ids)==ids,(a,s,k)
        results.append([names.index(r['outcome']) for r in rows])
    return np.array(results),sha(file)

def baseline(paired,hashes):
    rows=[]
    for s in spec['seeds']:
        path=old('TrackMax',s)
        result=load(path/'result.json')
        digest=sha(path/result['final_checkpoint'])
        assert digest==result['curve'][-1]['checkpoint_sha256']
        cases=[]
        for name,*_ in spec['six']:
            f=Path(str(path)+'-eval')/'ppo'/name/'0-500/cases.jsonl'
            h=sha(f)
            assert h==load(f.parent/'completion.json')['sha256']['cases.jsonl']
            hashes[f'original-s{s}/{name}']=h
            data=[json.loads(line) for line in f.read_text().splitlines()]
            assert [r['initial_state_sha256'] for r in data]==paired[name]
            assert all(r['case_id']==i and r['scene_seed']==1000+i and r['checkpoint_sha256']==digest for i,r in enumerate(data))
            cases.append([names.index(r['outcome']) for r in data])
        rows.append(cases)
    return np.stack(rows,axis=1)

def summary(root):
    e4=root==R
    labels=['TrackMax','B'] if e4 else ['half','large']
    scenes=spec['six']+(spec['scale'] if e4 else [])
    paired={}; hashes={}; arrays={}; lines=[]
    slices=[(scene[0],slice(i,i+1)) for i,scene in enumerate(scenes)]+[('六场宏平均',slice(6)),('原五场外推宏平均',slice(1,6))]
    if e4:slices.append(('圆场 20/25/30 宏平均',slice(7,10)))
    for a in labels:
        rows=[]
        for s in spec['seeds']:
            arr,digest=validate(a,s,False,paired)
            rows.append(arr)
            hashes[f'{a}-s{s}.json']=digest
        arrays[a]=x=np.stack(rows,axis=1)
        for k,sl in slices:
            rates=[100*(x[sl]==i).mean() for i in range(3)]
            by_seed=100*(x[sl]==0).mean(axis=(0,2))
            lines.append(f'|{a}|{k}|'+''.join(f'{v:.3f}|' for v in rates)+' / '.join(f'{v:.2f}' for v in by_seed)+'|')
    intro=['# '+('E4 十人训练' if e4 else 'E5 开局敏感性'),'',
           '种子 101–105，测试 case 0–499，场景种子 1000–1499，机器人不可见，时限 25 秒。每臂每场 2500 局。使用末次 PPO 权重。','']
    if e4:
        d=(arrays['TrackMax'][7:10]==0).astype(int)-(arrays['B'][7:10]==0).astype(int)
        ci=bootstrap(d)
        passed=ci[0]>0
        v=dict(criterion='TrackMax minus B, mean success over circle 20/25/30, paired 95% CI lower > 0',
               passed=passed,delta_pp=float(100*d.mean()),ci95_pp=ci,per_seed_pp=(100*d.mean((0,2))).tolist(),
               scenes=spec['scale'][1:],bootstrap=spec['bootstrap'],rng=spec['rng'],files=hashes,protocol_sha256=sha(R/'protocol.json'))
        with (root/'verdict.json').open('x') as f:json.dump(v,f,indent=2)
        intro += [f"主判据{'通过' if passed else '未通过'}。统一 r10 的 20/25/30 人圆场，TrackMax 减 B 宏平均成功率差 {v['delta_pp']:+.3f} 个百分点，95% 区间 [{ci[0]:+.3f}, {ci[1]:+.3f}]。下界须严格大于零。种子与同号跨场案例配对重采样 10000 次，随机种子 20261216。",'',
                  '预登记未指定扩展半径。原 scale 是方场，此处圆场半径统一 10 米，起终点间距 20 米，与 r4 的路程不同。训练、选模及开发曲线均为 10 人。','']
    else:
        intro+=['只报告。half 和 large 分别将汇聚点纵向范围和裁剪后的出生半径同时乘 0.5 和 1.5，沿用原到达时间公式。训练人数为 5。','']
        ref=baseline(paired,hashes)
        intro+=['复用原版 1.0 的配对结果。下列差值为原五个外推场宏平均成功率变化，按种子和同号跨场案例共抽 10000 次，随机种子 20261216。','']
        for a in labels:
            d=(arrays[a][1:6]==0).astype(int)-(ref[1:6]==0).astype(int)
            lo,hi=bootstrap(d)
            intro.append(f'{a} 相对原版 {100*d.mean():+.3f} 个百分点，95% 区间 [{lo:+.3f}, {hi:+.3f}]。')
        intro.append('')
    with (root/'summary.md').open('x') as f:
        f.write('\n'.join(intro+['|臂|场景|成功 %|碰撞 %|超时 %|各种子成功 %（101–105）|','|---|---|---:|---:|---:|---|']+lines)+'\n')
    return hashes

if __name__=='__main__':
    paired={}
    for a in arms:validate(a,101,True,paired)
    assert len(paired)==10
    d=np.zeros((3,5,500),int)
    d[0,:,:250]=1
    d[1]=-d[0]
    assert bootstrap(d)==[0.,0.] and bootstrap(np.ones_like(d))==[100.,100.]
    print('640 smoke outcomes paired, shared-case bootstrap tests passed')

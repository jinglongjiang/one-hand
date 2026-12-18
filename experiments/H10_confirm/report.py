from prepare import R, get, sha, save, check, norm, cli
import difflib, json, math, sys
import numpy as np

spec=get(R/'protocol.json')
old=get(R/'inputs.json')
names=['ReachGoal','Collision','Timeout']
newtags=[f'{a}-s{s}' for s in range(106,111) for a in ('tsmaxcs','B')]
initial=get(R/'local-initial.json')

def validate(data,scenes,tag,digest,n,paired):
    assert set(data)=={s[0] for s in scenes}
    for scene in scenes:
        k=scene[0]
        item=data[k]
        assert item['scene']==scene and item['observed']==scene[2:] and item['visible'] is False
        assert item['tag']==tag and item['checkpoint_sha256']==digest
        start=spec['first'] if scene in spec['new'] else 0
        rows=item['rows']
        assert len(rows)==n
        for i,r in enumerate(rows,start):
            assert r['case_id']==i and r['scene_seed']==1000+i and r['outcome'] in names
            assert 0<r['time']<=25 and len(bytes.fromhex(r['initial_state_sha256']))==32
        ids=[r['initial_state_sha256'] for r in rows]
        assert len(set(ids))==n and paired.setdefault(k,ids)==ids, (tag,k,'initial state mismatch')
        if k in initial: assert initial[k][:n]==ids

def bootstrap(d):
    # Each row is a paired seed, each column a case cluster shared by all scenes.
    rng=np.random.default_rng(spec['rng'])
    n=spec['bootstrap']
    seeds=rng.integers(0,5,(n,5))
    cases=rng.integers(0,500,(n,500))
    assert d.shape==(len(spec['new']),5,500)
    sums=d.sum(axis=0)
    values=np.empty(n)
    for j in range(0,n,100):
        values[j:j+100]=sums[seeds[j:j+100,:,None],cases[j:j+100,None,:]].mean((1,2))/len(d)
    return np.percentile(values*100,[2.5,97.5]).tolist()

def smoke():
    assert len(initial)==6 and len(get(R/'school-initial.json'))==6
    for k,v in get(R/'school-initial.json').items():
        assert [r['initial_state_sha256'] for r in v['rows']]==initial[k][:20]
    print('school / local initial hashes: 120/120')
    paired={}
    for a in ['tsmaxcs','B','mixed','sarl','dsrnn','pss','orca']:
        if a in ('tsmaxcs','B'):
            tag=a+'-s106'
            p=R/'smoke'/tag
            digest=sha(check(p,a,106,True))
            print('\n'.join(difflib.unified_diff(cli(a,106),norm(get(p/'manifest.json')['command']),fromfile='formal',tofile='smoke',lineterm='')))
            scenes=spec['new']
        else:
            tag=a+'-s101'
            digest=old[tag]['sha']
            scenes=spec['new'][:1]
        data=get(R/'smoke-eval'/f'{tag}.json')
        validate(data,scenes,tag,digest,20,paired)
        print(tag,[(k,x['observed'],x['rows'][0]['case_id'],x['rows'][-1]['case_id']) for k,x in data.items()])
    assert len(paired)==5
    # Opposite per-case contrasts cancel exactly only with shared cross-scene draws.
    d=np.zeros((5,5,500),dtype=int)
    d[0,:,:250]=1; d[1]=-d[0]
    assert bootstrap(d)==[0.,0.] and bootstrap(np.ones_like(d))==[100.,100.]
    print('paired bootstrap tests passed')

def summarize():
    paired={}; results={}; hashes={}; metrics={}
    inputs={**old,**get(R/'trained.json')}
    for block,tags in [('new',newtags),('old',newtags),('new',list(old))]:
        for tag in tags:
            path=R/'results'/f'{block}-{tag}.json'
            data=get(path)
            validate(data,spec[block],tag,inputs[tag]['sha'],500,paired)
            hashes[path.name]=sha(path)
            results[block,tag]=data
    assert len(results)==51 and len(paired)==11
    lines=['# 独立确认组','', '不可见机器人，25 秒。新场景 case 2000–2499，原六场 0–499。固定 ORCA 每场只运行一次。共同成功时间按与同种子 TrackMax 都成功的案例计算，分别列出 TrackMax 和对照的秒数。','']
    for title,block,tags in [('新种子 · 新场景','new',newtags),('新种子 · 原六场','old',newtags),('旧种子 · 新场景','new',list(old))]:
        lines+=['## '+title,'','|臂|场景|局数|成功 %|碰撞 %|超时 %|共同成功数|TrackMax 秒|对照秒|','|---|---|---:|---:|---:|---:|---:|---:|---:|']
        metrics[title]={}
        for arm in dict.fromkeys(t.split('-')[0] for t in tags):
            selected=[t for t in tags if t.startswith(arm+'-')]
            def array(key,ts):
                return np.array([[[r[key] for r in results[block,t][s[0]]['rows']] for t in ts] for s in spec[block]])
            out=array('outcome',selected)
            time=array('time',selected)
            if arm=='tsmaxcs':
                ref,rt=out,time
                if title=='新种子 · 新场景': main=out
            elif title=='新种子 · 新场景':
                d=(main=='ReachGoal').astype(int)-(out=='ReachGoal').astype(int)
            group={}
            for k,label in enumerate([s[0] for s in spec[block]]+['宏平均']):
                sl=slice(None) if label=='宏平均' else slice(k,k+1)
                x=out[sl]
                rates=[float(100*(x==o).mean()) for o in names]
                common=(ref[sl]=='ReachGoal') & (x=='ReachGoal')
                if arm=='tsmaxcs': common[:]=False
                times=[float(np.broadcast_to(t[sl],common.shape)[common].mean()) if common.any() else None for t in (rt,time)]
                group[label]=dict(n=x.size,rates_pct=dict(zip(names,rates)),common=int(common.sum()),common_seconds=times)
                values=[f'{v:.3f}' if v is not None else '—' for v in times]
                lines.append(f'|{arm}|{label}|{x.size}|'+''.join(f'{v:.2f}|' for v in rates)+f'{int(common.sum()) if arm!="tsmaxcs" else "—"}|'+'|'.join(values)+'|')
            metrics[title][arm]=group
        lines.append('')
    ci=bootstrap(d)
    passed=ci[0]>0
    verdict=dict(criterion='new seeds 106-110, new scenes, macro SR tsmaxcs minus B, paired lower 95% CI > 0',
        passed=passed,delta_pp=float(d.mean()*100),ci95_pp=ci,bootstrap=10000,rng=20261216,
        resampling='paired seeds and case IDs, one shared case draw across all scenes and sampled seeds',
        per_seed_pp=(100*d.mean((0,2))).tolist(),metrics=metrics,files=hashes,protocol_sha256=sha(R/'protocol.json'))
    lines[2:2]=[f'主判据{"通过" if passed else "未通过"}。新种子在五个新场景的宏平均成功率差为 {d.mean()*100:+.3f} 个百分点，95% 区间 [{ci[0]:+.3f}, {ci[1]:+.3f}]。下界须严格大于零。种子和案例配对重采样 10000 次，同号案例跨场景共抽，随机种子 20261216。','']
    save(R/'verdict.json',verdict)
    (R/'summary.md').write_text('\n'.join(lines)+'\n')
    return passed

if __name__=='__main__':
    if sys.argv[1]=='smoke': smoke()
    else:
        assert sys.argv[1]=='summary'
        summarize()

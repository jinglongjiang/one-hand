import json,sys
import numpy as np
from protocol import ARMS,SEEDS,SCENES,OUT,ROOT,reference,sha,save

def read(p):
    return json.loads(p.read_text())

def interval(d):
    assert d.shape==(5,5,500)
    rng=np.random.default_rng(20261216)
    seeds=rng.integers(0,5,(10000,5))
    cases=rng.integers(0,500,(10000,500))
    totals=d.sum(axis=0)
    values=np.empty(10000)
    for i in range(0,10000,100):
        values[i:i+100]=totals[seeds[i:i+100,:,None],cases[i:i+100,None,:]].mean((1,2))*20
    return np.percentile(values,[2.5,97.5]).tolist()

def validate(path,arm,seed,smoke):
    cfg=read(path/'config.json')
    ck=read(path/'training.json')['sha']
    assert ck==sha(path/'final.pt')
    assert (cfg['arm'],cfg['seed'],cfg['scene'],cfg['visible'],cfg['dt'],cfg['smoke'])==(arm,seed,SCENES[0],False,.25,smoke)
    b,budget=(28,200000000) if arm=='height' else (16,20000000)
    assert cfg['first_scene_seed']==2000+10000000*(seed-100)
    assert (cfg['batch'],cfg['budget'],cfg['rollout'])==(b,budget,30)
    assert cfg['actual_steps']==(2 if smoke else budget//(30*b))*30*b
    n=20 if smoke else 500
    results=[]
    for scene in SCENES:
        data=read(path/(scene[0]+'.json'))
        assert data['scene']==scene and data['observed']==scene[2:] and data['visible'] is False
        assert (data['arm'],data['seed'],data['checkpoint_sha256'])==(arm,seed,ck)
        rows=data['rows']
        assert len(rows)==n
        ref=reference(seed,scene[0])
        for i,row in enumerate(rows):
            assert row['case_id']==i and row['scene_seed']==1000+i and row['outcome'] in OUT
            assert row['initial_state_sha256']==ref[i]['initial_state_sha256'] and 0<row['time']<=25
            assert row['steps']*.25==row['time'] and np.isfinite(row['path_length'])
        results.append([OUT.index(row['outcome']) for row in rows])
    return results

def summarize():
    matrix={'TrackMax':np.array([[[OUT.index(r['outcome']) for r in reference(s,scene[0])] for s in SEEDS] for scene in SCENES])}
    files={}
    for arm in ARMS:
        x=[]
        for s in SEEDS:
            p=ROOT/'runs'/f'{arm}-s{s}'
            x.append(validate(p,arm,s,False))
            for f in p.glob('*.json'): files[str(f.relative_to(ROOT))]=sha(f)
        matrix[arm]=np.array(x).transpose(1,0,2)
    lines=['# E2 / E3 主协议六场','', '5C 训练，种子 101–105。每臂每种子取末次完整更新，六场各 500 局。测试 case 0–499，机器人不可见，25 秒。训练量与动作接口不同，比较的是移植版。详见 port.md。','',
        '|方法|每种子默认预算|实际环境步|','|---|---:|---:|',
        '|CrowdNav++、CrowdNav++-max|20,000,000|19,999,680|','|HEIGHT|200,000,000|199,999,800|','',
        '五个外推场等权。按配对种子和同号案例分组重采样 10,000 次，同一组案例索引跨场复用，随机种子 20261216。95% 区间下界须严格大于 0。','',
        '|实验|成功率差|百分点|95% 区间|结论|','|---|---|---:|---|---|']
    records=[]
    for key,left,right in [('E2','TrackMax',ARMS[0]),('E2','TrackMax','height'),('E3',ARMS[1],ARMS[0])]:
        d=(matrix[left][1:]==0).astype(int)-(matrix[right][1:]==0).astype(int)
        ci=interval(d)
        passed=ci[0]>0
        verdict=('领先' if passed else '未证实领先') if key=='E2' else ('迁移成立' if passed else '适用范围，未证实迁移')
        records.append(dict(experiment=key,left=left,right=right,delta_pp=float(d.mean()*100),ci95_pp=ci,
                        per_seed_pp=(d.mean((0,2))*100).tolist(),passed=passed,verdict=verdict))
        lines.append(f'|{key}|{left} − {right}|{d.mean()*100:+.3f}|[{ci[0]:+.3f}, {ci[1]:+.3f}]|{verdict}|')
    records.insert(2,dict(experiment='E2',right='H2INT',passed=None,verdict='no public implementation'))
    lines+=['','H2INT — no public implementation（检索截至 2026-12-18）。','',
            '|方法|场景|成功 %|碰撞 %|超时 %|','|---|---|---:|---:|---:|']
    for arm,x in matrix.items():
        for label,m in list(zip([s[0] for s in SCENES],x))+[('外推宏平均',x[1:])]:
            lines.append(f'|{arm}|{label}|'+''.join(f'{100*(m==k).mean():.3f}|' for k in range(3)))
    save(ROOT/'verdict.json',dict(rows=records,bootstrap=10000,rng=20261216,freeze_sha256=sha(ROOT/'freeze.sha256'),files=files))
    with (ROOT/'summary.md').open('x') as f:f.write('\n'.join(lines)+'\n')

if __name__=='__main__':
    assert sys.argv[1]=='test'
    d=np.zeros((5,5,500),int)
    d[0,:,:250]=1
    d[1]=-d[0]
    assert interval(d)==[0.,0.] and interval(np.ones_like(d))==[100.,100.]
    for a in ARMS: validate(ROOT/'smoke/check2'/f'{a}-s101',a,101,True)
    for s in SEEDS:
        for scene in SCENES: reference(s,scene[0])
    print('PASS: paired bootstrap and 360 smoke cases, 30 TrackMax files')

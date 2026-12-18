"""yi-28, offline analysis only. Smoke additionally checks the original TrackMax evaluator."""
from pathlib import Path
import hashlib, json, sys, traceback, time
import numpy as np

D = Path(__file__).resolve().parent
P = D.parents[1]
sys.path.insert(0, str(P/'H10/stats'))
from archive import scenes, seeds, T, read, sha
M = read(P/'H10/stats/manifest.json')
spec = read(P/'H9/robust/inputs.json')
names = {T:'TrackMax', 'B':'B', 'mixed':'variable-count', 'sarl':'SARL',
         'dsrnn':'DS-RNN', 'pssfix':'PSS-Social', 'orca':'ORCA'}
pool = {'mean':'B/results-full/runs/full-s{}-eval',
        'max':'H6/abl-pool/full-max-s{}-eval',
        'smax':'E-results/laptop/runs/full-smax-s{}-eval',
        'sgmax':'E-results/school/runs/full-sgmax-s{}-eval',
        'lse':'E-results/local/runs/full-lse-s{}-eval',
        'pma':'E-results/4090/runs/full-pma-s{}-eval',
        'group':'G-results/local/runs/full-group-s{}-eval',
        'ego':'E-results/local/runs/full-ego-s{}-eval',
        'mean-pma':'E-results/4090/runs/full-mean-s{}-eval'}
outcomes = ['ReachGoal','Collision','Timeout']
dt = .25
small = sys.argv[1:] == ['--smoke']
assert small or sys.argv[1:] == ['--full']
size = 20 if small else 500
bs = 100 if small else 10000
rng = np.random.default_rng(20261216)
si = rng.integers(0,5,(bs,5))
ci = rng.integers(0,size,(bs,size))
weights = np.zeros((bs,size))
np.add.at(weights,(np.arange(bs)[:,None],ci),1)
seed_weight = np.stack([(si==i).sum(1) for i in range(5)])
inputs = {}
def save(name, data):
    with (D/name).open('x') as f:
        f.write(data if isinstance(data,str) else json.dumps(data,indent=1,ensure_ascii=False,allow_nan=False)+'\n')

def sample(x):
    # seed x case x statistics. Counts preserve the same crossed draws in every scene.
    flat = x.reshape(5,size,-1)
    y = sum((weights @ b)*w[:,None] for b,w in zip(flat,seed_weight))
    assert np.allclose(y[0],flat[si[0,:,None],ci[0,None,:]].sum((0,1)))
    return np.concatenate([flat.sum((0,1))[None],y]).reshape(bs+1,*x.shape[2:])

def rows(path,sc):
    done = read(path.parent/'completion.json')
    h = sha(path)
    assert done['status']=='COMPLETED' and done['sha256'][path.name]==h,path
    inputs[str(path.relative_to(P))] = h
    rr = [json.loads(x) for x in path.read_text().splitlines()]
    assert len(rr)==500 and all((r['case_id'],r['scene'],r['scene_seed'],r['initial_state_sha256'])==
        (i,sc,1000+i,spec['initial'][sc][i]) and r['outcome'] in outcomes for i,r in enumerate(rr)),path
    return rr[:size]

def metrics(path,rr,sc):
    n = int(sc.split('_h')[-1])
    with np.load(path) as z:
        steps,r,h = z['steps'][:size],z['robot'][:size],z['humans'][:size,:101,:n]
    assert np.array_equal(steps,[x['steps'] for x in rr]) and np.all((steps>0)&(steps<=100))
    assert np.array_equal(steps*dt,[x['time'] for x in rr])
    assert np.isfinite(h).all() and (h[...,4]>0).all()
    frames = np.arange(101)<=steps[:,None]
    assert np.isfinite(r[frames]).all() and np.all(r[:,0,1]==(-6 if sc=='circle_r6_h12' else -4))
    length = np.nansum(np.linalg.norm(np.diff(r[:,:,:2],axis=1),axis=-1),axis=1)
    np.testing.assert_allclose(length,[x['path_length'] for x in rr],atol=1e-10,rtol=0)
    # Simulator uses current pedestrian velocity and the robot's updated heading/speed.
    vel = r[:,:,3,None]*np.stack([np.cos(r[:,:,2]),np.sin(r[:,:,2])],-1)
    i,j = np.nonzero(frames[:,1:])
    humans = h[i,j]
    a = humans[:,:,:2]-r[i,j,None,:2]
    b = (humans[:,:,2:4]-vel[i,j+1,None])*dt
    dot = lambda x,y: np.einsum('ijk,ijk->ij',x,y)
    d2 = dot(b,b)
    u = np.divide(-dot(a,b),d2,out=np.zeros_like(d2),where=d2>0).clip(0,1)
    q = a + u[:,:,None]*b
    gap = (np.sqrt(dot(q,q))-humans[:,:,4]-.3).min(1)
    offset = np.cumsum(steps,dtype=int)-steps
    minimum = np.minimum.reduceat(gap,offset)
    close = np.add.reduceat((gap<.2).astype(int),offset)
    assert np.array_equal(minimum<0,[x['outcome']=='Collision' or x.get('timeout_overlap_human') is not None for x in rr]),path
    ok = np.array([x['outcome']=='ReachGoal' for x in rr])
    assert (steps[ok]>1).all()
    accel = np.diff(vel,axis=1)/dt
    jerk = np.diff(accel,axis=1)/dt
    avg = lambda z: np.nansum(np.linalg.norm(z,axis=-1),axis=1)/(steps-(100-z.shape[1])).clip(1)
    return np.column_stack((ok,length,steps*dt,minimum,100*close,avg(accel),avg(jerk),steps))

def block(a,s,sc):
    entry = M[f'0/{a}/{s}/{sc}']
    f = P/entry['file']
    rr = rows(f,sc)
    tr = f.with_name('traj.npz')
    ck = spec['inputs'][('pss' if a=='pssfix' else a)+f'-s{s}']
    assert entry['sha256']==inputs[entry['file']] and entry['ck']==ck['sha']
    assert all(r['checkpoint_sha256']==entry['ck'] for r in rr)
    assert sha(tr)==entry['traj']==read(f.parent/'completion.json')['sha256']['traj.npz']
    inputs[str(tr.relative_to(P))] = entry['traj']
    return metrics(tr,rr,sc)

def smoke():
    from p4.prototypes.kinematic_handoff import traj_record as rec
    from p4.evaluation import SCENES
    import torch
    torch.set_num_threads(1)
    assert [x[0] for x in SCENES]==scenes
    cfg = rec.yaml_file(rec.NATIVE/'configs/sim_benchmark.yaml')
    assert cfg['Robot']['common']['visible'] is False and cfg['Robot']['order']==2
    assert cfg['Sim']['time_step']==dt and cfg['Sim']['time_limit']==25 and cfg['Sim']['fixed_goal']
    assert cfg['Robot']['common']['radius']==.3 and cfg['Human']['policy']['name']=='orca'
    ck=spec['inputs']['tsmaxcs-s101']
    agent=rec.Learned(ck['ck'],ck['sha'],'tsmax')
    agent.label=T
    out=D/('smoke-'+str(time.time_ns()))
    test=rec.record_scene(agent,scenes[0],SCENES[0],cfg,list(range(20)),out)
    ref=rows(P/M['0/tsmaxcs/101/'+scenes[0]]['file'],scenes[0])
    for a,b in zip(test,ref):
        for k in ('case_id','initial_state_sha256','checkpoint_sha256','outcome','steps','scene_seed','scene'):
            assert a[k]==b[k],(k,a[k],b[k])
    np.testing.assert_allclose(metrics(out/'traj.npz',test,scenes[0]),block(T,101,scenes[0]),atol=1e-9)
    print('20/20',ck['sha'],SCENES,flush=True)
    return out

def estimates(x):
    # 1 count, 6 numerators, step denominator
    with np.errstate(invalid='ignore',divide='ignore'):
        m=x[...,1:7]/x[...,0,None]
        m[...,3]=x[...,4]/x[...,7]
    return m

def stat(x):
    sums=[]
    for a in names:
        own = x[a]
        sums.append(own*own[...,0,None])
    for a in list(names)[1:]:
        both=x[a][...,0,None]*x[T][...,0,None]
        sums.extend([x[T]*both,x[a]*both])
    return sample(np.stack(sums,axis=2))

def fmt(x):
    return ' / '.join(f'{v:.4f}' if np.isfinite(v) else 'NA' for v in x)

def diff(x):
    good=np.isfinite(x[1:]).all(axis=1)
    if not np.isfinite(x[0]).all() or not good.any():return 'NA',int(good.sum())
    lo,hi=np.percentile(x[1:][good],[2.5,97.5],axis=0)
    return ' / '.join(f'{v:+.4f} [{l:+.4f}, {h:+.4f}]' for v,l,h in zip(x[0],lo,hi)),int(good.sum())

def report(stats):
    lines=['# E1　主协议成功局的效率、净距与平滑度','',
    '仅描述，不设通过线。主协议 robot.visible=false，5C 单列。外推为后五场分别计算后等权平均。每场按种子×case 的成功记录合并，另列跨场合并用于核对既有共同成功时间。全体成功指各臂自己的成功集，共同成功指该对手与 TrackMax 在相同场、种子和 case 均成功。全体差含成功样本构成差异。共同成功也只描述交集，不能推广至失败局。','',
    '**每格依次为路径 m / 用时 s / 最小净距 m / 不适步 % / 加速度 m·s⁻² / jerk m·s⁻³**。差值为 TrackMax 减对手，不适差单位为百分点。净距越大越好，其余越低越好。','',
    'Δt=0.25 s。路径按相邻位置欧氏距离求和，用时为实际步数乘 Δt。复现 CrowdSim.step 的相对运动线段最近距，机器人取更新后速度和朝向，行人取步前速度，扣双方半径。每局取全程最小净距。不适为净距严格小于 0.2 m 的步数除以该集合总步数，含终步。使用真实行人，排除填充和终局后续帧。平滑度用世界系速度 v(cosθ,sinθ) 的一阶、二阶时间差分，取二维范数后局内平均，含起始静止速度，末尾不补零。除不适外各局等权。','',
    '配对百分位 95% CI，NumPy default_rng(20261216)，先抽 10000×5 个种子，再抽 10000×500 个 case，所有臂和场共用同一行抽样，重算分子分母。无成功时记 NA，不补零，区间只取有定义的重采样，列出有效次数，稀疏交集区间需谨慎。ORCA 仅 500 局/场，配对时跨种子共享，n 为配对记录数，独立 case 不增加。','',
    '来源为 '+str(P/'H10/stats/manifest.json')+' 的 0/ 不可见分支，逐块校验 SHA256、步数、时间、路径、碰撞、初态及权重。原版 dsrnn 与 pssfix，排除移植版和旧版。原始路径和哈希见同目录 inputs.json，复算入口 analyze.py --full（输出目录须无同名文件）。']
    for label,sums,m in [('外推五场宏平均',stats[1:].sum(0),estimates(stats[1:]).mean(0))]+[(sc,x,estimates(x)) for sc,x in zip(scenes,stats)]+[('外推合并交集核对（非宏平均）',stats[1:].sum(0),estimates(stats[1:].sum(0)))]:
        lines.extend(['','## '+label,'','|臂|全体 n|全体成功|共同 n|共同成功·对手|共同成功·TrackMax|','|---|---:|---|---:|---|---|',
                      f'|TrackMax|{int(sums[0,0,0])}|{fmt(m[0,0])}|—|—|见各对手行|'])
        cirows=[]
        for k,a in enumerate(list(names)[1:],1):
            t=7+2*(k-1)
            own=int(sums[0,k,0])//(5 if a=='orca' else 1)
            lines.append(f'|{names[a]}|{own}|{fmt(m[0,k])}|{int(sums[0,t,0])}|{fmt(m[0,t+1])}|{fmt(m[0,t])}|')
            d,n=diff(m[:,0]-m[:,k])
            e,o=diff(m[:,t]-m[:,t+1])
            cirows.append(f'|{names[a]}|{d}|{n}|{e}|{o}|')
        lines+=['','|TrackMax 减|全体成功差 [95% CI]|有效次数|共同成功差 [95% CI]|有效次数|','|---|---|---:|---|---:|']+cirows
    return '\n'.join(lines)+'\n'

def pooling():
    lines=['# E6　先空间后时间的八种方案','',
           '主协议、原开局、固定五人训练，末轮 PPO，s101–105，每场每种子 500 局。六场列为成功率 %，顺序为 '+'、'.join(scenes)+'。外推为后五场等权，S/C/T 为成功、碰撞、超时百分比。差值统一对主表 B，单位为百分点，区间同 E1 的成组配对法。每行来源中 {} 取种子，<scene> 取场名。','',
           '|方案|5C|10S|10C|20S|12C|20S宽|外推 S/C/T|外推成功差 [95% CI]|逐局来源|','|---|---:|---:|---:|---:|---:|---:|---|---|---|']
    data={}
    for a,pattern in pool.items():
        z=np.zeros((6,5,size,3))
        for i,sc in enumerate(scenes):
            for j,s in enumerate(seeds):
                if small and (i or j):continue
                path=P/pattern.format(s)/'ppo'/sc/'0-500/cases.jsonl'
                rr=rows(path,sc)
                z[i,j]=np.eye(3)[[outcomes.index(r['outcome']) for r in rr]]
        data[a]=z
        rates=z.mean((1,2))*100
        if a=='mean-pma':continue
        delta=sample(100*(z-data['mean'])[1:,:,:,0].mean(0))/(5*size)
        ci95=np.percentile(delta[1:],[2.5,97.5])
        cells='|'.join(f'{x:.2f}' for x in rates[:,0])
        macro=' / '.join(f'{x:.2f}' for x in rates[1:].mean(0))
        lines.append(f'|{a}|{cells}|{macro}|{delta[0]:+.2f} [{ci95[0]:+.2f}, {ci95[1]:+.2f}]|{P/pattern}/ppo/<scene>/0-500/cases.jsonl|')
    pma=100*(data['pma']-data['mean-pma'])[1:,:,:,0].mean()
    lines+=['',f"pma 历史同机对照为 {P/pool['mean-pma']}/ppo/<scene>/0-500/cases.jsonl，相对该母体为 {pma:+.2f} pp。所有数据均来自本地存档。逐局初态与主表核对，训练机器差异仍可能混杂。",'',
    'mean 为 B，max 逐通道取最大，smax 取绝对值最大者并保留符号，sgmax 先做 sparsemax 门控再逐通道取最大，lse 是可学习逐通道温度的 log-mean-exp，pma 是机器人查询的 sparsemax 加权和。group 同时改为空间分组注意力、组内均值和组间机器人查询。ego 保留均值，仅换自车坐标表示。后两行不能解释为单独替换池化的效果。max 行不含时间优先或汇聚开局。','',
    '实现见 '+str(P/'H6/opponents3-src/p4/prototypes/kinematic_handoff/pooling.py')+'。表为已有结果横比，无新增训练或晋级裁决。']
    return '\n'.join(lines)+'\n'

def main():
    if small: out=smoke()
    else:
        gate=read(D/'smoke.json')
        assert gate['script']==sha(__file_path) and gate['status']=='COMPLETED'
    for tag,r in spec['inputs'].items():
        if r['ck']:assert sha(Path(r['ck']))==r['sha'],tag
    stats=[]
    for sc in scenes:
        x={}
        for a in names:
            items=[block(a,s,sc) for s in ([101] if a=='orca' or small else seeds)]
            x[a]=np.broadcast_to(np.stack(items),(5,size,8))
        stats.append(stat(x))
        print('validated',sc,flush=True)
        if small:break
    table=pooling()
    if small:
        assert len(table.splitlines())>=15
        report(np.stack(stats*6))
        save('smoke.json',dict(status='COMPLETED',matched=20,scene=scenes[0],seed=101,record=str(out),script=sha(__file_path),weights=30))
        return
    stats=np.stack(stats)
    check=estimates(stats[1:].sum(0))
    orig=read(P/'H10/stats/intervals.json')
    for k,a in enumerate(list(names)[1:6]):
        exp=next(r['grouped'] for r in orig if r['group']=='主表' and r['b']==a and r['metric']=='共同成功秒')
        delta=check[:,7+2*k,1]-check[:,8+2*k,1]
        np.testing.assert_allclose([delta[0],*np.percentile(delta[1:],[2.5,97.5])],exp,atol=1e-8)
    save('inputs.json',inputs)
    save('pooling.md',table)
    save('summary.md',report(stats))
    save('DONE.json',dict(status='COMPLETED',E1='COMPLETED',E6='COMPLETED',blocks=186,episodes=93000,replicates=bs,seed=20261216,script=sha(__file_path),files={f:sha(D/f) for f in ['inputs.json','summary.md','pooling.md','smoke.json']}))

__file_path=Path(__file__)
if __name__=='__main__':
    try:main()
    except Exception:
        if not small and not (D/'DONE.json').exists():save('DONE.json',dict(status='FAILED',traceback=traceback.format_exc()))
        raise

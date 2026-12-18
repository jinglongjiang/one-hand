"""Run the registered conditions in order. One worker per checkpoint, CPU only."""
import hashlib, json, os, subprocess, sys, time, traceback
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor, as_completed
import numpy as np
R=Path(__file__).resolve().parent
P=R.parents[1]
sys.path.insert(0,str(P/'H7/responsive/src/scripts/responsive'))
import chain as h7
sys.path.pop(0)
CONDS=['S5','S1-01','S1-02','S2','S4','S6']
OUT=['ReachGoal','Collision','Timeout']
M=json.loads((R/'inputs.json').read_text())
ARMS=M['arms']
assert ARMS==h7.ARMS and M['scenes']==h7.SCENES
NAMES=dict(zip(ARMS,['TrackMax','B','mixed','SARL','DS-RNN','PSS','ORCA']))
NAMES.update(dict(zip(CONDS,['S5 四米感知','S1 位置 0.1 m，速度 0.2 m/s','S1 位置 0.2 m，速度 0.4 m/s',
                             'S2 偏好速度 0.25–1.75 m/s','S4 Social Force 行人','S6 ETH/UCY 回放'])))

def save(name,obj):
    path=R/name
    with path.with_suffix(path.suffix+'.tmp').open('x') as f:
        f.write(obj if isinstance(obj,str) else json.dumps(obj,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    assert not path.exists()
    path.with_suffix(path.suffix+'.tmp').rename(path)

def scenes(cond):
    return [M['scenes'][0],*M['windows']] if cond=='S6' else M['scenes']

def validate(obj,cond,tag,scene,count):
    assert (obj['condition'],obj['tag'],obj['arm'],obj['scene'],obj['checkpoint_sha256'])==(
        cond,tag,tag.split('-')[0],scene,M['inputs'][tag]['sha'])
    rows=obj['rows']
    assert len(rows)==count
    keys=['initial_state_sha256']
    if cond in ('S4','S6'): keys+=['trajectory_sha256']
    if cond.startswith('S1'): keys+=['noise_sha256']
    for i,row in enumerate(rows):
        assert row['case_id']==i and row['outcome'] in OUT and 1<=row['steps']<=100
        assert all(len(bytes.fromhex(row[k]))==32 for k in keys)
        if cond!='S6':
            assert row['original_sha256' if cond=='S2' else keys[0]]==M['initial'][scene][i]
    return [tuple(r[k] for k in keys) for r in rows]

def gate(cond):
    scene='Univ' if cond=='S6' else M['scenes'][0]
    reference=None
    for arm in ARMS if cond in ('S5','S6') else ARMS[:1]:
        tag=arm+'-s101'
        obj=json.loads((R/'smoke'/cond/tag/(scene+'.json')).read_text())
        ids=validate(obj,cond,tag,scene,20)
        if reference is None: reference=ids
        assert reference==ids
        s=obj['stats']
        if cond=='S5':
            assert s['masked']>0
            if arm=='tsmaxcs': assert s['empty']==s['zero_pool']>0
        if cond.startswith('S1'): assert min(s['std'])>0
        if cond=='S2': assert s['outside']>0
        if cond=='S4': assert s['sf_checks']==s['frames']>0
        if cond=='S6': assert s['seen_peak']>20 and s['moving']>0

def admit(last):
    while True:
        wait=15-(time.monotonic()-last)
        if wait>0: time.sleep(wait)
        load=os.getloadavg()[0]
        mem=int(next(x.split()[1] for x in Path('/proc/meminfo').read_text().splitlines() if x.startswith('MemAvailable:')))
        gpu=int(subprocess.check_output(['nvidia-smi','--query-gpu=memory.used','--format=csv,noheader,nounits'],text=True).strip())
        if load<=11.5 and mem>=6291456 and gpu<=9728:
            return load,mem,gpu
        time.sleep(30)

def result_table(cond,arrays,scene_names):
    # H7 uses the same case draws for all arms and independent draws for each scene.
    comparisons=h7.stats({a:np.where(np.isnan(v),np.nan,(v==0).astype(np.float32)) for a,v in arrays.items()},'success')
    report={}
    for a,x in arrays.items():
        metrics={}
        for k,scene in enumerate(scene_names+['extrapolation']):
            group=x[k] if k<6 else x[1:]
            if np.isnan(group).any():
                continue
            values={o:float(100*np.mean(group==i)) for i,o in enumerate(OUT)}
            if a!='tsmaxcs':
                c=comparisons[a][(h7.SCENES+['extrapolation'])[k]]
                if np.isfinite(c['difference_pp']):
                    values.update(c)
            metrics[scene]=values
        report[a]=metrics
    return report

def robust_claim(metrics):
    return all(metrics[a].get('extrapolation',{}).get('ci95_pp',[-1])[0]>0 for a in ARMS[1:6])

def summarize(cond,errors):
    data={a:np.full((6,5,500),np.nan,dtype=np.float32) for a in ARMS}
    names=scenes(cond)
    pairs={}
    checks={}
    for tag,spec in M['inputs'].items():
        arm,seed=tag.split('-s')
        for j,scene in enumerate(names):
            path=R/'results'/cond/tag/(scene+'.json')
            try:
                if cond=='S6' and j==0:
                    outcomes=spec['five']
                else:
                    if path.with_suffix('.error').exists():
                        raise RuntimeError(path.with_suffix('.error').read_text())
                    raw=path.read_bytes()
                    obj=json.loads(raw)
                    ids=validate(obj,cond,tag,scene,500)
                    assert pairs.setdefault(scene,ids)==ids, (tag,scene,'pair mismatch')
                    checks[f'{tag}/{scene}']=hashlib.sha256(raw).hexdigest()
                    outcomes=[r['outcome'] for r in obj['rows']]
                assert len(outcomes)==500
                data[arm][j,int(seed)-101]=[OUT.index(o) for o in outcomes]
            except Exception:
                errors[tag+'/'+scene]=traceback.format_exc()
    data['orca'][:,1:]=data['orca'][:,:1]
    metrics=result_table(cond,data,names)
    robust=robust_claim(metrics)
    status=('PARTIAL' if checks else 'FAILED') if errors else 'COMPLETED'
    return dict(status=status,robust=robust,metrics=metrics,errors=errors,sha256=checks)

def markdown(results):
    lines=['# TrackMax 鲁棒性评测','',
           '成功、碰撞、超时均为百分比。差值为 TrackMax 减对应臂成功率（百分点），括号内为配对 95% 区间。种子与场景内 case 配对重采样 10000 次，seed 20261216。五个学习对手的外推下界均大于零才标稳健。ORCA 只运行一次。缺项不参与裁决。','']
    for cond,item in results.items():
        lines+=['## '+NAMES[cond]+' · '+item['status']+(' · 稳健' if item.get('robust') else ''),'']
        if cond=='S6':
            lines+=['每域 500 个不同起点。按文件可选最多互不重叠的 25 秒窗口数为 '+ '、'.join(
                d+' '+str(sum(x['nonoverlap'] for x in files.values())) for d,files in M['counts'].items())+
                '。其余窗口存在时间重叠，不能视作独立样本。区间仅为条件性估计。5C 复用原合成参考。PSS 仍按原策略从全部可见人中选最近五人并计算全体统计。','']
        lines+=['| 臂 | 场景 | 成功 | 碰撞 | 超时 | 成功差 [95% CI] |','|---|---|---:|---:|---:|---:|']
        for a,m in item.get('metrics',{}).items():
            for key in ['extrapolation',*scenes(cond)]:
                v=m.get(key)
                name={'extrapolation':'外推',M['scenes'][0]:'5C'}.get(key,key)
                nums=' | '.join('%.2f'%v[o] for o in OUT) if v else '— | — | —'
                diff='%.3f [%.3f, %.3f]'%(v['difference_pp'],*v['ci95_pp']) if v and 'ci95_pp' in v else '—'
                lines.append(f'| {NAMES[a]} | {name} | {nums} | {diff} |')
        if item['errors']:
            lines+=['','未完成或未通过核验的单元见 verdict.json，涉及 '+ '、'.join(item['errors'])]
        lines.append('')
    return '\n'.join(lines)+'\n'

def work(cond,tag,proc):
    code=proc.wait()
    if code:
        raise RuntimeError(f'{cond} {tag} exit {code}, see logs/{cond}-{tag}.log')

def dispatch(cond,errors,last):
    # Start each worker from this thread so the 15 s spacing covers condition boundaries too.
    pending={}
    with ThreadPoolExecutor(max_workers=8) as pool:
        def collect():
            task=next(as_completed(pending))
            tag=pending.pop(task)
            try: task.result()
            except Exception: errors[tag]=traceback.format_exc()
        for tag,spec in M['inputs'].items():
            if len(pending)==8: collect()
            load,mem,gpu=admit(last)
            src=spec['src']
            env=dict(os.environ,PYTHONPATH=f'{src}:{src}/third_party/KinematicRL',OMP_NUM_THREADS='1',
                     OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',CUDA_VISIBLE_DEVICES='',PYTHONDONTWRITEBYTECODE='1')
            with (R/'logs'/f'{cond}-{tag}.log').open('x') as log:
                proc=subprocess.Popen(['nice','-n','19',str(h7.PYTHON),str(R/'evaluate.py'),tag,cond,'results'],
                                      env=env,stdout=log,stderr=subprocess.STDOUT)
            last=time.monotonic()
            print(time.strftime('%F %T'),cond,tag,proc.pid,load,mem,gpu,flush=True)
            pending[pool.submit(work,cond,tag,proc)]=tag
        while pending: collect()
    return last

def main():
    assert os.getsid(0)==os.getpid() and os.getsid(0)!=int(sys.argv[1])
    assert os.getpriority(os.PRIO_PROCESS,0)==19 and os.environ['OMP_NUM_THREADS']=='1'
    subprocess.run(['sha256sum','--check','--quiet','freeze.sha256'],cwd=R,check=True)
    (R/'logs').mkdir()
    results={}
    last=0
    for cond in CONDS:
        errors={}
        try:
            gate(cond)
            last=dispatch(cond,errors,last)
            results[cond]=summarize(cond,errors)
        except Exception:
            errors['condition']=traceback.format_exc()
            results[cond]=dict(status='FAILED',errors=errors)
        save(cond+'.json',results[cond])
        print(time.strftime('%F %T'),cond,results[cond]['status'],flush=True)
    states={k:v['status'] for k,v in results.items()}
    status='COMPLETED' if set(states.values())=={'COMPLETED'} else ('FAILED' if set(states.values())=={'FAILED'} else 'PARTIAL')
    save('verdict.json',dict(status=status,bootstrap=dict(n=10000,seed=20261216),windows=M['counts'],conditions=results))
    save('summary.md',markdown(results))
    save('DONE.json',dict(status=status,conditions=states,traceback={k:v['errors'] for k,v in results.items() if v['errors']},
                          finished=time.strftime('%F %T %Z')))

if __name__=='__main__':
    try: main()
    except BaseException:
        save('DONE.json',dict(status='FAILED',traceback=traceback.format_exc()))
        raise

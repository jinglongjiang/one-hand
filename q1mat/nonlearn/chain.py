import json, os, subprocess, sys, time, traceback
from pathlib import Path
import numpy as np
P=Path('/home/abc/temp/paper4-transformer/p0'); O=P/'H7/nonlearn'; SRC=P/'H7/q1mat-src'
PYTHON=P/'D/venv-sb3/bin/python'
SCENES=['circle_r4_h5','square_w10_h10','circle_r4_h10','square_w10_h20','circle_r6_h12','square_w14_h20']
METHODS=['orca','sf','ilqr']; OUTCOMES=['ReachGoal','Collision','Timeout']

def save(path,obj):
    tmp=path.with_suffix('.tmp'); tmp.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n'); os.replace(tmp,path)

def read(path,n):
    rows=[json.loads(x) for x in path.read_text().splitlines()]
    assert [r['case_id'] for r in rows]==list(range(n))
    assert all(r['outcome'] in OUTCOMES and len(r['initial_state_sha256'])==64 and 0<=r['time']<=25 for r in rows)
    return rows

def values(rows):
    return np.array([[100.*(r['outcome']==v) for v in OUTCOMES]+[r['time']] for r in rows])

def report():
    rng=np.random.default_rng(20261216); seeds=rng.integers(0,5,(10000,5)); results={}
    case_idx={s:rng.integers(0,500,(10000,500)) for s in SCENES}
    lines=['# 非学习基线', '', '六场各 500 局；时间为所有局均值。速度投影到机器人朝向，线速度与角速度命令由差速模型追踪：线加速度 clip ±0.3 m/s²，角加速度按原模型 clip，dt 0.25 s，|v|≤1 m/s。ORCA 期望速度 1 m/s；SF 使用 socialforce 默认参数、可见行人位置/速度，行人目标由当前速度外推；iLQR 为训练专家。', '', '差值为 tsmaxcs − 基线。固定基线，将 tsmaxcs 的五个训练种子及每场 500 个配对 case 分别重采样，10000 次，seed 20261216，百分位 95% CI；基线并非五次独立训练。', '', '|方法|场景|成功 %|碰撞 %|超时 %|平均时间 s|', '|---|---|---:|---:|---:|---:|']
    difflines=['', '|方法|场景|指标|差值|95% CI|','|---|---|---|---:|---:|']
    for method in METHODS:
        results[method]={}
        for scene in SCENES:
            a=read(O/f'results/{method}/ppo/{scene}/0-500/cases.jsonl',500)
            models=[read(P/f'E-local/runs/full-tsmaxcs-s{s}-eval/ppo/{scene}/0-500/cases.jsonl',500) for s in range(101,106)]
            assert all([x['initial_state_sha256'] for x in a]==[x['initial_state_sha256'] for x in rows] for rows in models)
            base=values(a); arr=np.stack([values(x) for x in models])-base[None,:,:]
            mean=base.mean(0); point=arr.mean((0,1)); boot=np.empty((10000,4))
            for i in range(0,10000,200):
                boot[i:i+200]=arr[seeds[i:i+200,:,None],case_idx[scene][i:i+200,None,:]].mean((1,2))
            ci=np.percentile(boot,[2.5,97.5],axis=0)
            results[method][scene]={'metrics':mean.tolist(),'tsmaxcs_minus_baseline':point.tolist(),'ci95':ci.T.tolist()}
            lines.append('| '+method+' | '+scene+' | '+' | '.join(f'{x:.2f}' for x in mean)+' |')
            for j,label in enumerate(['成功 pp','碰撞 pp','超时 pp','时间 s']):
                difflines.append(f'| {method} | {scene} | {label} | {point[j]:+.2f} | [{ci[0,j]:+.2f}, {ci[1,j]:+.2f}] |')
    save(O/'results.json',results); (O/'summary.md').write_text('\n'.join(lines+difflines)+'\n')

def admit():
    mem={x.split()[0].rstrip(':'):int(x.split()[1]) for x in Path('/proc/meminfo').read_text().splitlines() if len(x.split())>=2 and x.split()[1].isdigit()}
    gpu=subprocess.check_output(['nvidia-smi','--query-gpu=memory.used','--format=csv,noheader,nounits'],text=True,timeout=10).splitlines()
    return os.getloadavg()[0]<=12 and mem['MemAvailable']>=6*1024*1024 and all(int(x.strip())<=9728 for x in gpu)

def main():
    for method in METHODS:
        smoke=O/f'smoke/{method}/ppo/{SCENES[0]}/0-20/cases.jsonl'
        rows=read(smoke,20)
        base=read(P/f'E-local/runs/full-tsmaxcs-s101-eval/ppo/{SCENES[0]}/0-500/cases.jsonl',500)
        assert [r['initial_state_sha256'] for r in rows]==[r['initial_state_sha256'] for r in base[:20]]
    env=dict(os.environ,PYTHONPATH=f'{SRC}/third_party/KinematicRL:{SRC}',OMP_NUM_THREADS='1',OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='1',CUDA_VISIBLE_DEVICES='')
    for method in METHODS:
        while not admit(): time.sleep(300)
        time.sleep(15)
        if not admit():
            while not admit(): time.sleep(300)
        with (O/f'{method}.log').open('w') as log:
            subprocess.run(['nice','-n','19',str(PYTHON),str(O/'evaluate.py'),'--method',method,'--count','500','--output',str(O/'results'/method)],env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
    report()

if __name__=='__main__':
    try:
        main(); save(O/'DONE.json',{'status':'COMPLETED','error':None})
    except BaseException as e:
        save(O/'DONE.json',{'status':'FAILED','error':repr(e),'traceback':traceback.format_exc()}); raise

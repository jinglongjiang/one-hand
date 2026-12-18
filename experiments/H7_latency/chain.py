import json, os, shlex, subprocess, sys, time, traceback
from pathlib import Path
O=Path('/home/abc/temp/paper4-transformer/p0/H7/latency'); SRC=O.parent/'q1mat-src'; PY='/home/abc/temp/paper4-transformer/p0/D/venv-sb3/bin/python'
HOSTS={'local':(str(O),PY,6), 'school':('/home/poult/Jasper的文档/paper4/q1latency','/home/poult/Jasper的文档/paper4/W4-kinematic/jasper_w4_kinematic/bin/python',6), 'laptop':('/home/jasper/temp/paper4/q1latency','/home/jasper/temp/paper4/futtok-r3/venv/bin/python',3.5), '4090':('/home/abc/temp/paper4/q1latency','/root/temp/paper4-p0E/venv/bin/python',8)}
PROBE='import os,json; m={x.split()[0][:-1]:int(x.split()[1]) for x in open("/proc/meminfo") if len(x.split())>1 and x.split()[1].isdigit()}; print(json.dumps({"load":os.getloadavg(),"available":m["MemAvailable"]}))'

def save(path,obj):
    t=path.with_suffix('.tmp'); t.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n'); os.replace(t,path)

def call(host,args,**kw):
    command=args if host=='local' else ['ssh','-oBatchMode=yes','-oConnectTimeout=5',host,' '.join(shlex.quote(str(x)) for x in args)]
    return subprocess.run(command,check=True,text=True,timeout=kw.pop('timeout',30),**kw)

def probe(host):
    x=json.loads(call(host,['python3','-c',PROBE],capture_output=True).stdout)
    if x['load'][0]>=3 or x['available']<HOSTS[host][2]*1024*1024: return None
    if host in ('local','4090'):
        used=call(host,['nvidia-smi','--query-gpu=memory.used','--format=csv,noheader,nounits'],capture_output=True).stdout.splitlines()
        if any(int(v.strip())>(9728 if host=='local' else 20480) for v in used): return None
    if host=='4090':
        free=int(call(host,['df','--output=avail','-k','/'],capture_output=True).stdout.splitlines()[-1])
        if free < 3.5*1024*1024: return None
    return x

def stage(host):
    root=HOSTS[host][0]; call(host,['mkdir','-p',root+'/src',root+'/weights'])
    for source,dest in [(str(SRC)+'/',root+'/src/'),(str(O/'weights')+'/',root+'/weights/')]:
        subprocess.run(['rsync','-a','--exclude=.git','--protect-args',source,host+':'+dest],check=True,timeout=240)
    subprocess.run(['rsync','-a','--protect-args',str(O/'bench.py'),str(O/'eval-opponent.py'),host+':'+root+'/'],check=True,timeout=120)

def run(host,load):
    root,python,_=HOSTS[host]
    if host!='local': stage(host)
    # Recheck after transfer and the required 15-second spacing.
    time.sleep(15)
    current=probe(host)
    if not current: return False
    if host=='local': source=SRC; output=O/'results.json'
    else: source=Path(root)/'src'; output=Path(root)/'results.json'
    env=['env','OMP_NUM_THREADS=1','OPENBLAS_NUM_THREADS=1','MKL_NUM_THREADS=1','CUDA_VISIBLE_DEVICES=',f'PYTHONPATH={source}/third_party/KinematicRL:{source}',f'Q1_MACHINE={host}']
    cmd=['nice','-n','19',*env,python,str(Path(root)/'bench.py'),'--output',str(output)]
    with (O/'bench.log').open('w') as log: call(host,cmd,stdout=log,stderr=subprocess.STDOUT,timeout=7200)
    if host!='local': subprocess.run(['rsync','-a','--protect-args',host+':'+str(output),str(O/'results.json')],check=True,timeout=120)
    result=json.loads((O/'results.json').read_text()); result['meta']['machine_role']=host; result['meta']['admission']=current
    save(O/'results.json',result); return True

def plot():
    import matplotlib; matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    data=json.loads((O/'results.json').read_text()); fig,ax=plt.subplots(figsize=(7.2,4.3))
    colors=['#a44e36','#626c77','#41807a','#a28342','#7770a3','#668ba5']
    for color,(arm,series) in zip(colors,data['results'].items()):
        x=[5,10,15,20]; ax.plot(x,[series[str(n)]['median_ms'] for n in x],marker='o',label=arm,color=color)
        ax.plot(x,[series[str(n)]['p95_ms'] for n in x],linestyle='--',alpha=.55,color=color)
    ax.set(xlabel='People',ylabel='Single-step inference (ms)',xticks=[5,10,15,20]); ax.spines[['top','right']].set_visible(False)
    ax.legend(ncol=3,frameon=False); fig.tight_layout(); fig.savefig(O/'latency.png',dpi=300)
    lines=['# CPU 单步推理耗时','','单线程、batch=1、真实 s101 权重；预热 50 次、测 1000 次。实线为中位数，虚线为 p95。时间包含 NumPy 转 tensor、策略动作和 tensor 转 NumPy；DS-RNN 槽位对齐在计时前完成。',f"机器：{data['meta']['machine_role']}；测前一分钟负载 {data['meta']['load_start'][0]:.3f}。",'','| 方法 | 人数 | 中位数 ms | p95 ms |','|---|---:|---:|---:|']
    for arm,series in data['results'].items():
        for n,r in series.items(): lines.append(f"| {arm} | {n} | {r['median_ms']:.3f} | {r['p95_ms']:.3f} |")
    (O/'summary.md').write_text('\n'.join(lines)+'\n')

def main():
    smoke=json.loads((O/'smoke.json').read_text()); assert smoke['results']['tsmaxcs']['5']['n']==10
    while True:
        for host in HOSTS:
            try: load=probe(host)
            except (OSError,subprocess.SubprocessError,ValueError): continue
            if load and run(host,load): plot(); return
        time.sleep(300)

if __name__=='__main__':
    try: main(); save(O/'DONE.json',{'status':'COMPLETED','error':None})
    except BaseException as e: save(O/'DONE.json',{'status':'FAILED','error':repr(e),'traceback':traceback.format_exc()}); raise

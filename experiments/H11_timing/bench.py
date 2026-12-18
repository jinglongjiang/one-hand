import argparse, hashlib, importlib.util, json, os, platform, statistics, time
from copy import deepcopy
from pathlib import Path
import numpy as np
import torch
from stable_baselines3 import PPO
from crowd_sim.wrappers.obswrapper import PastObsStackingWrapper
from p4.prototypes.kinematic_handoff.run import NATIVE,yaml_file
from p4.prototypes.kinematic_handoff.six_scenes import FrozenSceneCrowdSim
from p4.prototypes.kinematic_handoff.varying import VisibleHumanMask,encode_varying
HERE=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('eval_opponent',HERE/'eval-opponent.py'); opponent=importlib.util.module_from_spec(spec); spec.loader.exec_module(opponent)
ARMS=['tsmaxcs','mother','mixed','sarl','dsrnn','pss']
EXPECTED={'tsmaxcs':'3b6315b4aa8e464551034e8d44826cecba85de0011be6557906992ee9ff03297','mother':'5e0fffcf55c5c803eebd0d5671fdb58494b84af5c6b59f5214e11341f2b73295','mixed':'fadb6027bf63ffe6c6320aa1346be1c6965cef37561fe66969d5be60853a7c3b','sarl':'fe997f6580a0559228ddf301bb91012a1a272603c00cdc9f129f0b5f48c50940','dsrnn':'9e5178abadd1125d486c1095c70e6b31629579519d28c0daa1626ae0506b4316','pss':'84f71cbdc05430a5f54cbe42f55a0c73073df59d1b28666adb4719c42423d18a'}

def observation(n):
    s=deepcopy(yaml_file(NATIVE/'configs/sim_benchmark.yaml')); s['Sim'].update(human_range=[n],max_human_num=20,circle_radius=4,square_width=10)
    env=PastObsStackingWrapper(VisibleHumanMask(FrozenSceneCrowdSim(s,render_mode='train')),n_past=4)
    try:
        for case in range(500):
            obs,_=env.reset(options={'phase':'test','test_case':case,'rule':'circle_crossing'})
            if int(np.count_nonzero(env.unwrapped.sensor_mask[-1]))==n:
                # At reset all four frames repeat one state; map packed slots to IDs for DS-RNN.
                frames=np.array(obs,copy=True).reshape(4,128)
                ids=np.flatnonzero(env.unwrapped.sensor_mask[-1]); aligned=frames.copy()
                for frame in aligned:
                    packed=frame[8:108].reshape(20,5).copy(); hp=np.zeros((20,5),dtype=frame.dtype); hp[:,:2]=-100; hp[ids]=packed[:len(ids)]
                    frame[8:108]=hp.ravel(); frame[-20:]=0; frame[-20+ids]=1
                return np.array(obs,dtype=np.float32),aligned.ravel(),case,env.unwrapped,s["Human"]
        raise RuntimeError(f'no fully visible reset for {n}')
    finally: env.close()

def load(arm):
    ck=HERE/'weights'/f'{arm}.zip'; assert hashlib.sha256(ck.read_bytes()).hexdigest()==EXPECTED[arm]
    if arm in ('mixed','sarl','dsrnn','pss'):
        policy=opponent.Agent(str(ck),arm).policy
    else:
        policy=PPO.load(str(ck),device='cpu').policy; policy.set_training_mode(False); enc=policy.features_extractor; enc.forward_method=lambda obs:encode_varying(enc,obs,20)
    return policy

def timeit(fn,warm,reps):
    for _ in range(warm): fn()
    out=[]
    for _ in range(reps):
        s=time.perf_counter(); fn(); out.append((time.perf_counter()-s)*1000)
    return {'samples_ms':out,'mean_ms':statistics.mean(out),'median_ms':statistics.median(out),'p95_ms':float(np.percentile(out,95)),'n':len(out)}

def main():
    p=argparse.ArgumentParser(); p.add_argument('--smoke',action='store_true'); p.add_argument('--output',type=Path,required=True); a=p.parse_args()
    torch.set_num_threads(1); assert torch.get_num_threads()==1
    import subprocess, shutil
    torch.set_num_interop_threads(1)
    assert os.sched_getaffinity(0)=={4} and all(os.environ[k+'_NUM_THREADS']=='1' for k in ('OMP','MKL','OPENBLAS'))
    def admit():
        while os.getloadavg()[0]>2:
            time.sleep(15)
        avail=int(next(x.split()[1] for x in open('/proc/meminfo') if x.startswith('MemAvailable:')))
        free=shutil.disk_usage('/').free
        gpu=subprocess.check_output(['nvidia-smi','--query-gpu=utilization.gpu,memory.used','--format=csv,noheader,nounits'],text=True).strip()
        assert avail>=8*1024**2 and free>=3.5*1024**3 and int(gpu.split(',')[1])<=20480
        return dict(load=os.getloadavg(),gpu_percent_used_MiB=gpu,mem_KiB=avail,disk_bytes=free)
    warm,reps=(2,3) if a.smoke else (50,1000)
    meta=dict(admission=admit(),machine='4090',cpu=4,torch=torch.__version__,warmup=warm,repetitions=reps,
              weights_sha256=EXPECTED,params={},seed=101,threads=1,batch=1)
    observations={n:observation(n) for n in (5,10,15,20)}
    results={}
    for arm in ARMS+['orca']:
        policy=load(arm) if arm!='orca' else None
        meta['params'][arm]=sum(p.numel() for p in policy.parameters() if p.requires_grad) if policy else 0
        if arm=='dsrnn': assert type(policy.features_extractor).__name__=='DSRNNEncoder'
        if arm=='pss': assert policy.features_extractor.net[0].in_features==37
        results[arm]={}
        for n,(obs,aligned,case,raw,cfg) in observations.items():
            assert len(raw.humans)==n and not raw.robot.visible and np.array_equal(obs,aligned)
            x=aligned if arm=='dsrnn' else obs
            if policy is None:
                agent=opponent.rec.OrcaRobot(1.,cfg)
                agent.reset(raw)
                def infer(): return agent.act(obs,raw)[0]
            else:
                def infer():
                    with torch.no_grad():
                        return policy._predict(torch.as_tensor(x,dtype=torch.float32).unsqueeze(0),deterministic=True).cpu().numpy()
            action=infer().reshape(2)
            assert np.isfinite(action).all() and np.allclose(action,infer().reshape(2))
            before=admit()
            assert before['load'][0]<=2
            r=timeit(infer,warm,reps)
            r.update(case=case,before=before,load_after=os.getloadavg(),action=action.tolist())
            assert r['load_after'][0]<=6.5 and min(r['samples_ms'])>0
            results[arm][n]=r
            print(arm,n,r['mean_ms'],flush=True)
    a.output.write_text(json.dumps(dict(meta=meta,results=results),allow_nan=False)+'\n')
if __name__=='__main__': main()

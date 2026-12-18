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
EXPECTED={'tsmaxcs':'3b6315b4aa8e464551034e8d44826cecba85de0011be6557906992ee9ff03297','mother':'5e0fffcf55c5c803eebd0d5671fdb58494b84af5c6b59f5214e11341f2b73295','mixed':'fadb6027bf63ffe6c6320aa1346be1c6965cef37561fe66969d5be60853a7c3b','sarl':'fe997f6580a0559228ddf301bb91012a1a272603c00cdc9f129f0b5f48c50940','dsrnn':'9e5178abadd1125d486c1095c70e6b31629579519d28c0daa1626ae0506b4316','pss':'3d4c0326f0927d026930864de0556a10eff55be429bbc50977d1eb4bd1df710d'}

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
                return np.array(obs,dtype=np.float32),aligned.ravel(),case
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
    return {'median_ms':statistics.median(out),'p95_ms':float(np.percentile(out,95)),'n':len(out)}

def main():
    p=argparse.ArgumentParser(); p.add_argument('--smoke',action='store_true'); p.add_argument('--output',type=Path,required=True); a=p.parse_args()
    torch.set_num_threads(1); assert torch.get_num_threads()==1
    load0=os.getloadavg(); assert a.smoke or load0[0]<3,load0
    arms=['tsmaxcs'] if a.smoke else ARMS; people=[5] if a.smoke else [5,10,15,20]
    observations={n:observation(n) for n in people}; result={'meta':{'load_start':load0,'torch':torch.__version__,'machine_role':os.environ.get('Q1_MACHINE','local'),'warmup':5 if a.smoke else 50,'repetitions':10 if a.smoke else 1000,'scope':'numpy observation to deterministic action, batch=1, CPU; DS-RNN slot alignment prepared before timing','weights_sha256':{k:EXPECTED[k] for k in arms}},'results':{}}
    for arm in arms:
        policy=load(arm); result['results'][arm]={}
        for n in people:
            load_before=os.getloadavg(); assert a.smoke or load_before[0]<3,load_before
            obs,aligned,case=observations[n]; x=aligned if arm=='dsrnn' else obs
            def infer():
                with torch.no_grad():
                    return policy._predict(torch.as_tensor(x,dtype=torch.float32).unsqueeze(0),deterministic=True).cpu().numpy()
            assert infer().shape==(1,2) and np.isfinite(infer()).all()
            r=timeit(infer,5 if a.smoke else 50,10 if a.smoke else 1000); r.update(case=case,load_before=load_before,load_after=os.getloadavg()); assert a.smoke or r['load_after'][0]<3,r['load_after']
            result['results'][arm][str(n)]=r; print(arm,n,json.dumps(r),flush=True)
    result['meta']['load_end']=os.getloadavg(); a.output.write_text(json.dumps(result,indent=2)+'\n')
if __name__=='__main__': main()

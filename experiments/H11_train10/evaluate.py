"""H7/H10 invisible protocol with H/scale variable width and test IDs 0..499."""
import sys,json,hashlib
from pathlib import Path
import numpy as np
import torch
from crowd_sim.wrappers.obswrapper import PastObsStackingWrapper
from p4.evaluation import SCENES
from p4.prototypes.kinematic_handoff import traj_record as rec
from p4.prototypes.kinematic_handoff.varying import VisibleHumanMask
from prepare import R,P,arms,load

torch.set_num_threads(1)
a,seed,ck,digest,out,mode=sys.argv[1:]
count={'smoke':20,'formal':500}[mode]
spec=load(R/'protocol.json')
assert list(map(list,SCENES))==spec['six']
sim=rec.yaml_file(rec.NATIVE/'configs/sim_benchmark.yaml')
assert sim['Robot']['common']['visible'] is False and sim['Human']['policy']['name']=='orca'
assert sim['Sim']['fixed_goal'] and sim['Sim']['time_limit']==25 and sim['Sim']['time_step']==.25
agent=rec.Learned(ck,digest,'mean' if a=='B' else 'tsmax')
assert agent.policy.features_extractor.max_human_num==arms[a][1]
initial=load(P/'H10/confirm/local-initial.json')
def run(scene):
    name,rule,n,r,w=scene
    rec.H=max(20,n)
    sim['Sim'].update(human_range=[n],max_human_num=rec.H,circle_radius=r,square_width=w)
    env=PastObsStackingWrapper(VisibleHumanMask(rec.FrozenSceneCrowdSim(sim,render_mode='train')),n_past=4)
    raw=env.unwrapped
    rows=[]
    try:
        for case in range(count):
            obs,_=env.reset(options=dict(phase='test',test_case=case,rule=rule))
            assert not raw.robot.visible and (len(raw.humans),raw.circle_radius,raw.square_width)==(n,r,w)
            assert raw.robot.py==-r and raw.robot.gy==r and raw.case_capacity['val']==1000
            assert raw.case_counter['test']==(case+1)%raw.case_size['test']
            fields=('px','py','vx','vy','radius','gx','gy','v_pref','theta')
            state=[[float(getattr(x,k)) for k in fields] for x in [raw.robot,*raw.humans]]
            h=hashlib.sha256(json.dumps(state,separators=(',',':'),allow_nan=False).encode()).hexdigest()
            if name in initial: assert h==initial[name][case],(name,case)
            agent.reset(raw)
            while True:
                action,_,_,_=agent.act(obs,raw)
                assert action.shape==(2,) and np.isfinite(action).all()
                obs,_,term,trunc,info=env.step(np.clip(action,env.action_space.low,env.action_space.high))
                if term or trunc:
                    flags=dict(ReachGoal=info['reachgoal'],Collision=info['collision'],Timeout=info['timeout'])
                    assert sum(flags.values())==1 and bool(flags['Timeout'])==bool(trunc)
                    rows.append(dict(case_id=case,scene_seed=1000+case,initial_state_sha256=h,
                                     outcome=next(k for k,v in flags.items() if v),time=float(raw.global_time)))
                    break
        print(name,count,len(raw.humans),raw.circle_radius,raw.square_width,raw.robot.visible,flush=True)
        return dict(scene=scene,visible=bool(raw.robot.visible),observed=[len(raw.humans),raw.circle_radius,raw.square_width],
                    arm=a,seed=int(seed),checkpoint_sha256=digest,rows=rows)
    finally:env.close()

data={s[0]:run(s) for s in spec['six']+(spec['scale'] if arms[a][1]==10 else [])}
with open(out,'x') as f:json.dump(data,f,allow_nan=False)

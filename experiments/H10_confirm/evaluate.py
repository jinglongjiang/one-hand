"""H7 reset and step semantics, with invisible robot and explicit test case IDs."""
import hashlib, json, sys
from pathlib import Path
import numpy as np
import torch
from crowd_sim.wrappers.obswrapper import PastObsStackingWrapper
from p4.evaluation import SCENES
from p4.prototypes.kinematic_handoff import traj_record as rec
from p4.prototypes.kinematic_handoff.varying import VisibleHumanMask

ROOT = Path(__file__).resolve().parent
spec = json.loads((ROOT/'protocol.json').read_text())
assert list(map(list,SCENES)) == spec['old']
torch.set_num_threads(1)
mode, tag, which, output = sys.argv[1:5]
arm = tag.split('-')[0]
sim = rec.yaml_file(rec.NATIVE/'configs/sim_benchmark.yaml')
assert sim['Robot']['common']['visible'] is False and sim['Human']['policy']['name']=='orca'
assert sim['Sim']['fixed_goal'] and sim['Sim']['time_limit']==25 and sim['Sim']['time_step']==.25
cksha = None
if mode != 'initial':
    if arm == 'orca':
        agent = rec.OrcaRobot(1.,sim['Human'])
    else:
        ck,cksha = sys.argv[5:]
        assert rec.sha256(ck)==cksha
        if arm in ('tsmaxcs','B'):
            agent = rec.Learned(ck,cksha)
        else:
            from opponent import Agent
            agent = Agent(ck,arm)

def run(scene):
    name,rule,n,r,w = scene
    sim['Sim'].update(human_range=[n],max_human_num=20,circle_radius=r,square_width=w)
    env = PastObsStackingWrapper(VisibleHumanMask(rec.FrozenSceneCrowdSim(sim,render_mode='train')),n_past=4)
    raw = env.unwrapped
    first = spec['first'] if scene in spec['new'] else 0
    count = 500 if mode=='formal' else 20
    rows = []
    try:
        for case in range(first,first+count):
            obs,_ = env.reset(options=dict(phase='test',test_case=case,rule=rule))
            assert not raw.robot.visible and (len(raw.humans),raw.circle_radius,raw.square_width)==(n,r,w)
            assert raw.robot.py == -r and raw.robot.gy == r and raw.case_capacity['val']==1000
            assert raw.case_counter['test']==(case+1)%raw.case_size['test']
            fields = ('px','py','vx','vy','radius','gx','gy','v_pref','theta')
            state = [[float(getattr(x,k)) for k in fields] for x in [raw.robot,*raw.humans]]
            sha = hashlib.sha256(json.dumps(state,separators=(',',':'),allow_nan=False).encode()).hexdigest()
            row = dict(case_id=case,scene_seed=1000+case,initial_state_sha256=sha)
            rows.append(row)
            if mode=='initial': continue
            agent.reset(raw)
            while True:
                action,_,_,_ = agent.act(obs,raw)
                assert action.shape==(2,) and np.isfinite(action).all()
                obs,_,term,trunc,info = env.step(np.clip(action,env.action_space.low,env.action_space.high))
                if term or trunc:
                    flags = dict(ReachGoal=info['reachgoal'],Collision=info['collision'],Timeout=info['timeout'])
                    assert sum(flags.values())==1 and bool(flags['Timeout'])==bool(trunc)
                    row.update(outcome=next(k for k,v in flags.items() if v),time=float(raw.global_time))
                    break
        assert len({x['initial_state_sha256'] for x in rows})==count
        return dict(scene=scene,observed=[len(raw.humans),raw.circle_radius,raw.square_width],
                    visible=bool(raw.robot.visible),tag=tag,checkpoint_sha256=cksha,rows=rows)
    finally:
        env.close()

scenes = [s for s in spec['old']+spec['new'] if which==s[0] or which in ('old','new') and s in spec[which]]
assert scenes
data = {s[0]:run(s) for s in scenes}
with open(output,'x') as f: json.dump(data,f,allow_nan=False)
print(tag,[(k,len(x['rows']),x['observed']) for k,x in data.items()],flush=True)

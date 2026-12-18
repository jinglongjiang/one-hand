import argparse, json, sys
from pathlib import Path
import numpy as np
import torch
sys.path.insert(0, '/home/abc/workspace/il_x_rl_search_20260930/vendor')
from socialforce import Simulator
from socialforce.potentials import PedPedPotential
from p4.evaluation import SCENES, run_scenes
from p4.prototypes.kinematic_handoff import traj_record as rec

class SocialForce:
    label = 'sf'
    def __init__(self, v0=2.1):
        # sf10: v0=10, sigma=0.3 as in the CrowdNav/RGL socialforce baseline; sf keeps the library default 2.1
        self.sim = Simulator(delta_t=.25, ped_ped=PedPedPotential(v0=v0, sigma=.3))
    def reset(self, raw):
        pass
    def act(self, obs, raw):
        r = raw.robot
        agents = [[r.px,r.py,r.vx*np.cos(r.theta),r.vx*np.sin(r.theta),r.gx,r.gy,.5,1.0]]
        for i,h in enumerate(raw.humans):
            if raw.sensor_mask[-1][i]:
                agents.append([h.px,h.py,h.vx,h.vy,h.px+h.vx,h.py+h.vy,.5,max(np.hypot(h.vx,h.vy),1e-3)])
        state = torch.tensor(agents, dtype=torch.float32)
        # Input columns: position, velocity, goal, relaxation time, preferred speed.
        state = torch.cat((state[:,:4],torch.zeros((len(state),2)),state[:,4:]), dim=1)
        vel = self.sim(state)[0,2:4].detach().numpy()
        speed = min(float(np.linalg.norm(vel)), 1.0)
        angle = np.arctan2(vel[1],vel[0])-r.theta if speed>1e-6 else 0.
        angle = np.arctan2(np.sin(angle),np.cos(angle))
        target = speed*max(np.cos(angle),0.)
        turn = np.sign(angle)*min(np.sqrt(2*r.alpha_max*abs(angle)),r.w_max)
        action = np.array([np.clip((target-r.vx)/raw.time_step,-r.a_max,r.a_max),np.clip((turn-r.vy)/raw.time_step,-r.alpha_max,r.alpha_max)])
        return action, np.nan, None, np.nan

def main():
    p=argparse.ArgumentParser(); p.add_argument('--method',choices=['orca','sf','sf10','ilqr'],required=True); p.add_argument('--count',type=int,required=True); p.add_argument('--output',type=Path,required=True)
    a=p.parse_args(); assert a.count in (20,500)
    torch.set_num_threads(1)
    sim=rec.yaml_file(rec.NATIVE/'configs'/'sim_benchmark.yaml')
    assert sim['Sim']['time_step']==.25 and sim['Robot']['order']==2 and sim['Robot']['common']['visible'] is False
    agent = rec.OrcaRobot(1.,sim['Human']) if a.method=='orca' else SocialForce() if a.method=='sf' else SocialForce(10.) if a.method=='sf10' else rec.ILQR()
    agent.label=a.method
    scenes=SCENES[:1] if a.count==20 else SCENES
    data={}
    for scene in scenes:
        name=scene[0]; out=a.output/'ppo'/name/f'0-{a.count}'
        rows=rec.record_scene(agent,name,scene,sim,list(range(a.count)),out)
        base=Path(f'/home/abc/temp/paper4-transformer/p0/E-local/runs/full-tsmaxcs-s101-eval/ppo/{name}/0-500/cases.jsonl')
        original=[json.loads(x) for x in base.read_text().splitlines()][:a.count]
        assert len(rows)==len(original)==a.count
        assert all(x['case_id']==i and x['initial_state_sha256']==y['initial_state_sha256'] for i,(x,y) in enumerate(zip(rows,original)))
        with np.load(out/'traj.npz') as z:
            for i,n in enumerate(z['steps']):
                assert np.max(np.abs(z['action'][i,:n,0])) <= .300001
                assert np.max(np.abs(z['robot'][i,:n+1,3])) <= 1.000001
        data[name]=rows
        print(json.dumps({'method':a.method,'scene':name,'n':a.count,'outcomes':{o:sum(r['outcome']==o for r in rows) for o in ('ReachGoal','Collision','Timeout')}}),flush=True)
    if a.count==500:
        cfg={'kind':'formal','evaluation':{'robot_visible':False,'case_start':0,'episodes':500,'scenes':[dict(zip(('name','rule','humans','circle_radius','square_width'),s)) for s in SCENES]}}
        metrics=run_scenes(cfg,lambda s:lambda case:data[s['name']][case])
        (a.output/'metrics.json').write_text(json.dumps(metrics,indent=2)+'\n')
if __name__=='__main__': main()

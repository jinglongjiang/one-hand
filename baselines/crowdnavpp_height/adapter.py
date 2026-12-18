import math
import numpy as np
import torch
from types import SimpleNamespace as NS
from crowd_sim.wrappers.obswrapper import PastObsStackingWrapper
from p4.evaluation import SCENES as native
from p4.prototypes.kinematic_handoff import traj_record as rec
from p4.prototypes.kinematic_handoff.varying import VisibleHumanMask
from protocol import GST_PATH, SCENES, OUT
from predict import GST

assert list(map(list,native)) == SCENES and SCENES[0]==['circle_r4_h5','circle_crossing',5,4,10]
angles = np.linspace(-np.pi,np.pi,180,endpoint=False)
rays = np.stack((np.cos(angles),np.sin(angles)))
increments = np.array([(v,w) for v in (.05,0,-.05) for w in (.1,0,-.1)])

def visible_discs(pos,radii):
    projection = pos @ rays
    disc = projection**2 + (radii**2 - (pos**2).sum(1))[:,None]
    distance = np.where((projection>0)&(disc>=0),projection-np.sqrt(disc.clip(min=0)),np.inf)
    hit = np.zeros(len(pos),bool)
    hit[distance.argmin(0)[distance.min(0)<=25]] = True
    return hit

def control(r,u,height):
    if height:
        v,w = np.clip([r.vx,r.vy]+increments[int(u[0])],[-.5,-1],[.5,1])
    else:
        speed = math.hypot(*u)
        err = math.atan2(u[1],u[0])-r.theta if speed>1e-6 else 0.
        err = math.atan2(math.sin(err),math.cos(err))
        v = min(1.,speed)*max(math.cos(err),0.)
        w = math.copysign(min(math.sqrt(2*r.alpha_max*abs(err)),r.w_max),err)
    return np.array([(v-r.vx)/.25,(w-r.vy)/.25])

class Batch:
    def __init__(self,scene,batch,height,training):
        self.scene,self.height,self.training = scene,height,training
        _,_,n,r,w = scene
        cfg = rec.yaml_file(rec.NATIVE/'configs/sim_benchmark.yaml')
        assert cfg['Robot']['common']['visible'] is False and cfg['Robot']['order']==2
        assert cfg['Human']['policy']['name']=='orca' and cfg['Sim']['fixed_goal']
        assert cfg['Sim']['time_step']==.25 and cfg['Sim']['time_limit']==25
        cfg['Sim'].update(human_range=[n],max_human_num=20,circle_radius=r,square_width=w)
        self.envs = [PastObsStackingWrapper(VisibleHumanMask(rec.FrozenSceneCrowdSim(cfg,render_mode='train')),n_past=4) for _ in range(batch)]
        self.raw = [e.unwrapped for e in self.envs]
        self.potential = np.zeros(batch)
        self.gst = None
        if not height:
            config = NS(humans=NS(radius=.3),robot=NS(radius=.3),sim=NS(predict_steps=5),reward=NS(collision_penalty=-20))
            self.gst = GST(GST_PATH,config,batch,n)
        self.lidar = torch.full((batch,1,180),25.)

    def reset(self,i,case):
        name,rule,n,r,w = self.scene
        phase = 'train' if self.training else 'test'
        if self.training: assert self.scene==SCENES[0]
        self.envs[i].reset(options=dict(phase=phase,test_case=case,rule=rule))
        env = self.raw[i]
        assert (len(env.humans),env.circle_radius,env.square_width)==(n,r,w)
        assert not env.robot.visible and env.robot.py==-r and env.robot.gy==r
        assert env.case_capacity['val']==1000 and env.case_capacity['test']==1000
        assert env.case_counter[phase]==(case+1)%env.case_size[phase]
        self.potential[i]=2*r
        if not self.training:
            import hashlib,json
            fields='px py vx vy radius gx gy v_pref theta'.split()
            state=[[float(getattr(a,k)) for k in fields] for a in [env.robot,*env.humans]]
            return hashlib.sha256(json.dumps(state,separators=(',',':'),allow_nan=False).encode()).hexdigest()

    def observe(self,done):
        robots,vel,humans,seen=[],[],[],[]
        for env in self.raw:
            r=env.robot
            c,s=math.cos(r.theta),math.sin(r.theta)
            h=np.array([[a.px-r.px,a.py-r.py,a.vx,a.vy,a.radius] for a in env.humans])
            if self.height:
                robots.append([r.px,r.py,r.gx,r.gy,r.theta])
                hit=env.sensor_mask[-1].copy()
                if hit.any():
                    ray_pos=h[hit,:2] @ [[c,-s],[s,c]]
                    hit[hit]=visible_discs(ray_pos,h[hit,4])
                ids=np.flatnonzero(hit)
                ids=ids[np.argsort(np.linalg.norm(h[ids,:2],axis=1),kind='stable')]
                x=np.full((len(h),4),15.)
                x[:len(ids)]=(h[ids,:4].reshape(-1,2) @ [[s,c],[-c,s]]).reshape(-1,4)
            else:
                robots.append([r.px,r.py,r.radius,r.gx,r.gy,1.,r.theta])
                vel.append([r.vx*c,r.vx*s])
                hit=env.sensor_mask[-1] & (np.linalg.norm(h[:,:2],axis=1)-r.radius-h[:,4]<=5)
                x=np.tile(np.where(hit[:,None],h[:,:2],15.),(1,6))
            humans.append(x)
            seen.append(hit)
        mask=torch.from_numpy(np.array(seen))
        obs=dict(robot_node=torch.tensor(robots,dtype=torch.float32)[:,None],
                 spatial_edges=torch.from_numpy(np.asarray(humans,dtype=np.float32)),
                 detected_human_num=mask.sum(1,keepdim=True).clamp_min(1).float())
        if self.height:
            obs['point_clouds']=self.lidar
            return obs,0.
        obs.update(temporal_edges=torch.tensor(vel,dtype=torch.float32)[:,None],visible_masks=mask)
        obs,rew=self.gst.process_obs_rew(obs,done)
        del obs['visible_masks']
        return obs,torch.from_numpy(rew)

    def step(self,i,u):
        env,raw=self.envs[i],self.raw[i]
        r=raw.robot
        v,w=r.vx,r.vy
        a=control(r,u,self.height)
        if self.training:
            gap=min(math.hypot(h.px-r.px,h.py-r.py)-r.radius-h.radius for h in raw.humans)
            d=math.hypot(r.gx-r.px,r.gy-r.py)
        _,_,term,trunc,info=env.step(np.clip(a,env.action_space.low,env.action_space.high))
        outcome=None
        if term or trunc:
            flags=[info['reachgoal'],info['collision'],info['timeout']]
            assert sum(flags)==1 and bool(flags[2])==bool(trunc)
            outcome=OUT[flags.index(1)]
        if not self.training: return outcome,0.
        if outcome: reward={OUT[0]:20. if self.height else 10.,OUT[1]:-20.,OUT[2]:0.}[outcome]
        elif gap<.25: reward=(gap-.25)*10*.25
        else:
            reward=2*(self.potential[i]-d)
            self.potential[i]=d
            if self.height: reward=max(-.25,min(.25,reward))
        if self.height: reward+=-.05*w*w+.1*min(v,0)-.025
        return outcome,reward

    def close(self):
        for env in self.envs: env.close()

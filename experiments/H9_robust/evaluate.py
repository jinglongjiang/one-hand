"""CPU evaluation only. Run in the source tree of the selected checkpoint."""
import fcntl, hashlib, importlib.util, json, sys, time, traceback
from collections import deque
from functools import lru_cache
from pathlib import Path
from types import SimpleNamespace
import numpy as np
import torch
from crowd_sim.common.types import ActionXY, ObservableState
from p4.evaluation import SCENES
from p4.prototypes.kinematic_handoff import traj_record as rec

R=Path(__file__).resolve().parent
P=R.parents[1]
M=json.loads((R/'inputs.json').read_text())
DATA=Path('/home/abc/temp/repro2/onesided/frozen/data')
VENDOR='/home/abc/workspace/il_x_rl_search_20260930/vendor'
NOISE={'S1-01':.1,'S1-02':.2}
OUT=('ReachGoal','Collision','Timeout')
torch.set_num_threads(1)

def digest(value):
    return hashlib.sha256(json.dumps(value,separators=(',',':'),allow_nan=False).encode()).hexdigest()

def initial(raw):
    return digest([[float(x) for x in h.get_full_state()] for h in [raw.robot,*raw.humans]])

def load_agent(arm, spec, sim):
    if arm=='orca':
        return rec.OrcaRobot(1.,sim['Human'])
    assert Path(rec.__file__).resolve().is_relative_to(Path(spec['src'])) if hasattr(Path,'is_relative_to') else Path(spec['src']) in Path(rec.__file__).resolve().parents
    if arm in ('tsmaxcs','B'):
        return rec.Learned(spec['ck'],spec['sha'])
    mod=importlib.util.spec_from_file_location('opponent',P/'H6/auto-chain/eval-opponent.py')
    lib=importlib.util.module_from_spec(mod)
    mod.loader.exec_module(lib)
    assert rec.sha256(spec['ck'])==spec['sha']
    agent=lib.Agent(spec['ck'],arm)
    if arm=='dsrnn':
        assert type(agent.enc).__name__=='DSRNNEncoder' and Path(spec['src']).name=='opponents3-src'
    return agent

@lru_cache(maxsize=2)
def recording(domain,name):
    path=DATA/(name+'.txt')
    assert rec.sha256(path)==M['counts'][domain][name]['sha']
    frame,person,x,y=np.loadtxt(path).T
    _,col=np.unique(person,return_inverse=True)
    slot=((frame-frame.min())/10).astype(int)
    xy=np.full((slot.max()+1,col.max()+1,2),np.nan)
    xy[slot,col]=np.stack((x,y),1)
    return int(frame.min()),xy

def replay(domain,case,robot):
    route=M['windows'][domain][case]
    name,slot,frame,_,start,goal=route
    first,xy=recording(domain,name)
    assert first+10*slot==frame
    delta=np.subtract(goal,start)
    robot.set(*start,*goal,0.,0.,np.arctan2(delta[1],delta[0]))
    # Identity columns are recording-wide. Compress only identities absent for this entire window.
    block=xy[slot:slot+64]
    ids=np.flatnonzero(np.isfinite(block[:,:,0]).any(0))
    block=block[:,ids]
    k,rem=np.divmod(np.arange(101)*5,8)
    pos=block[k].copy()
    between=rem!=0
    pos[between]+=(block[k[between]+1]-pos[between])*(rem[between,None,None]/8)
    assert np.array_equal(pos[::8],block[::5],equal_nan=True)
    vel=np.zeros_like(pos)
    step=np.diff(pos,axis=0)
    known=np.isfinite(step[:,:,0])
    vel[1:][known]=step[known]/.25
    traj=np.concatenate([pos,vel,np.full((*pos.shape[:2],1),.3)],2)
    assert np.all(np.linalg.norm(pos[0,np.isfinite(pos[0,:,0])]-start,axis=1)>=.6)
    sha=hashlib.sha256(ids.tobytes()+traj.tobytes()).hexdigest()
    return route,traj,sha

@lru_cache(None)
def sf_model():
    sys.path.insert(0,VENDOR)
    from socialforce import Simulator
    from socialforce.potentials import PedPedPotential
    return Simulator(delta_t=.25,tau=.5,oversampling=10,ped_ped=PedPedPotential(v0=2.1,sigma=.3))

def sf_step(humans):
    state=torch.tensor([[h.px,h.py,h.vx,h.vy,0,0,h.gx,h.gy,.5,h.v_pref] for h in humans],dtype=torch.float32)
    return sf_model()(state)[:,2:4].detach().numpy().copy()

def sf_actions(raw,sha,smoke):
    # Robot invisible. Use the native human integrator for the shared 100-step rollout.
    from copy import deepcopy
    path=R/('smoke-sf' if smoke else 'sf')/(sha+'.npy')
    path.parent.mkdir(exist_ok=True)
    with path.open('a+b') as f:
        fcntl.flock(f,fcntl.LOCK_EX)
        f.seek(0,2)
        if not f.tell():
            people=deepcopy(raw.humans)
            series=[]
            for _ in range(100):
                v=sf_step(people)
                series.append(v)
                for h,u in zip(people,v):
                    h.step(ActionXY(*u),.25)
            np.save(f,np.asarray(series),allow_pickle=False)
            f.flush()
        f.seek(0)
        v=np.load(f,allow_pickle=False)
    assert v.shape==(100,len(raw.humans),2) and np.isfinite(v).all() and np.any(v)
    if smoke:
        orca=np.asarray([h.act([o.get_observable_state() for o in raw.humans if o is not h]) for h in raw.humans])
        assert not np.allclose(orca,v[0])
    for i,h in enumerate(raw.humans):
        h.act=lambda ob,j=i: ActionXY(*v[raw.info['timestep'],j])
    return v

def stack(history,replaying):
    # Repack all four frames together, so gaps never alias a different person.
    union=np.unique(np.concatenate([f[1] for f in history])) if replaying else None
    width=max(20,len(union)) if replaying else 20
    buf=np.zeros((4,8+6*width),np.float32)
    people=buf[:,8:-width].reshape(4,width,5)
    people[:,:,:2]=-100
    for j,(r,ids,obs) in enumerate(history):
        slots=np.searchsorted(union,ids) if replaying else ids
        buf[j,:8]=r
        people[j,slots]=obs
        buf[j,8+width*5+slots]=1
    assert buf[-1,-width:].sum()==len(history[-1][1])
    return buf.reshape(-1),width

class Observed:
    def __init__(self,x):
        self.state=ObservableState(*x)
    def get_observable_state(self):
        return self.state

def choose(agent,arm,raw,hist,replaying):
    if arm=='orca':
        view=SimpleNamespace(robot=raw.robot,time_step=.25,humans=[Observed(x) for x in hist[-1][2]])
        return agent.act(None,view)[0]
    obs,width=stack(hist,replaying)
    # The original adapters take width from their own module. Each worker has one policy.
    rec.H=width
    if arm not in ('tsmaxcs','B'):
        agent.forward.__func__.__globals__['H']=width
    with torch.no_grad():
        return agent.policy._predict(torch.from_numpy(obs[None]),deterministic=True).cpu().numpy()[0]

def replay_step(robot,action,people,t):
    r=[robot.px,robot.py,robot.theta,robot.vx,robot.vy]
    collision=rec.first_collision(r,action,people,.25) is not None
    robot.step(action,.25)
    if t==99: return 'Timeout'
    if collision: return 'Collision'
    if robot.goal_dist()<robot.radius: return 'ReachGoal'

def evaluate(arm,agent,sim,cond,scene,count):
    import copy
    start=time.monotonic()
    smoke=count==20
    real=cond=='S6'
    cfg=copy.deepcopy(sim)
    if cond=='S5': cfg['Robot']['sensor']['scan_range']=4.
    if not real:
        _,rule,n,radius,square=next(x for x in SCENES if x[0]==scene)
        cfg['Sim'].update(human_range=[n],max_human_num=20,circle_radius=radius,square_width=square)
    raw=rec.FrozenSceneCrowdSim(cfg,render_mode='train')
    assert not raw.robot.visible and raw.robot_order==2 and raw.time_step==.25 and raw.time_limit==25
    assert raw.robot.radius==.3 and raw.robot.v_max==1 and raw.robot.w_max==np.pi
    rows=[]
    noise_samples=[]
    prefs=[]
    stats=dict(masked=0,empty=0,peak=0,seen_peak=0,frames=0,moving=0,sf_checks=0,zero_pool=0)
    handle=None
    if smoke and arm=='tsmaxcs' and cond=='S5':
        def check_pool(module,args):
            if not len(history[-1][1]):
                assert torch.count_nonzero(args[0][:,:-5])==0
                stats['zero_pool']+=1
        handle=agent.policy.features_extractor.output_layer.register_forward_pre_hook(check_pool)
    for case in range(count):
        robot=raw.robot
        extra={}
        if real:
            route,traj,extra['trajectory_sha256']=replay(scene,case,robot)
            live=np.flatnonzero(np.isfinite(traj[0,:,0]))
            init=digest([route,list(robot.get_full_state()),live.tolist(),traj[0,live].tolist()])
        else:
            packed,_=raw.reset(options=dict(phase='test',test_case=case,rule=rule))
            init=initial(raw)
            assert init==M['initial'][scene][case] and len(raw.humans)==n, (scene,case,init)
            if cond=='S2':
                extra['original_sha256']=init
                for h in raw.humans:
                    h.v_pref=1+1.5*(h.v_pref-1)
                    prefs.append(h.v_pref)
                init=initial(raw)
                assert init!=extra['original_sha256']
            if cond in NOISE:
                rng=np.random.default_rng([20261216,M['scenes'].index(scene),case])
                noise=rng.standard_normal((100,n,4))*NOISE[cond]*np.array([1,1,2,2])
                extra['noise_sha256']=hashlib.sha256(noise.tobytes()).hexdigest()
            if cond=='S4':
                series=sf_actions(raw,init,smoke)
                extra['trajectory_sha256']=hashlib.sha256(series.tobytes()).hexdigest()
        agent.reset(raw)
        history=deque(maxlen=4)
        for t in range(100):
            if real:
                live=np.flatnonzero(np.isfinite(traj[t,:,0]))
                truth=traj[t,live]
                seen=robot.sensor.scan(robot.get_position(),robot.theta,truth[:,:2])
                ids=live[seen]
                people=truth[seen].astype(np.float32)
                own=robot.get_full_state().to_numpy()
            else:
                seen=raw.sensor_mask[-1]
                ids=np.flatnonzero(seen)
                own=packed[:8]
                people=packed[8:].reshape(20,5)[:len(ids)].copy()
                if cond=='S5' or smoke:
                    truth=np.array([[h.px,h.py,h.vx,h.vy,h.radius] for h in raw.humans])
                    assert np.array_equal(seen,np.linalg.norm(truth[:,:2]-robot.get_position(),axis=1)<=raw.scan_range)
                    assert np.array_equal(people,truth[seen].astype(np.float32))
                if cond in NOISE:
                    before=people.copy()
                    people[:,:4]+=noise[t,ids]
                    if smoke:
                        assert np.array_equal(own,robot.get_full_state().to_numpy())
                        assert np.array_equal(people[:,4],before[:,4]) and np.all(packed[8:].reshape(20,5)[len(ids):,:2]==-100)
                        noise_samples.append(people[:,:4]-before[:,:4])
                if cond=='S4' and smoke:
                    assert np.array_equal(series[t],sf_step(raw.humans))
                    stats['sf_checks']+=1
            stats['frames']+=1
            stats['masked']+=len(seen)-len(ids)
            stats['empty']+=int(not len(ids))
            stats['peak']=max(stats['peak'],len(seen))
            stats['seen_peak']=max(stats['seen_peak'],len(ids))
            if smoke or real or cond=='S2':
                stats['moving']+=int(np.any(people[:,2:4]))
            history.extend([(own,ids,people)]*(1 if t else 4))
            action=choose(agent,arm,raw,history,real)
            assert action.shape==(2,) and np.isfinite(action).all()
            action=np.clip(action,raw.action_space.low,raw.action_space.high)
            if real:
                outcome=replay_step(robot,action,truth,t)
            else:
                if smoke:
                    shadow=copy.copy(robot)
                    expected=replay_step(shadow,action,truth,t)
                packed,_,term,trunc,info=raw.step(action)
                flags=[info[x] for x in ('reachgoal','collision','timeout')]
                assert sum(flags)==int(term or trunc) and bool(flags[2])==bool(trunc)
                outcome=OUT[flags.index(1)] if term or trunc else None
                if smoke:
                    assert expected==outcome and shadow.get_full_state()==robot.get_full_state()
            if outcome:
                rows.append(dict(case_id=case,initial_state_sha256=init,outcome=outcome,steps=t+1,**extra))
                break
    if handle: handle.remove()
    raw.close()
    assert len(rows)==count and stats['peak']>0
    if cond=='S5':
        assert stats['masked'] and raw.scan_range==4
        if smoke and arm=='tsmaxcs': assert stats['zero_pool']==stats['empty']>0
    if noise_samples:
        delta=np.concatenate(noise_samples)
        stats.update(mean=delta.mean(0).tolist(),std=delta.std(0).tolist())
        assert np.allclose(stats['std'],NOISE[cond]*np.array([1,1,2,2]),rtol=.1)
    if prefs:
        stats.update(vmin=min(prefs),vmax=max(prefs),outside=sum(x<.5 or x>1.5 for x in prefs))
        assert .25<=min(prefs)<.5 and 1.5<max(prefs)<=1.75 and stats['moving']
    if real:
        assert stats['moving']
        if smoke: assert stats['seen_peak']>20
    stats['seconds']=round(time.monotonic()-start,3)
    return dict(condition=cond,scene=scene,arm=arm,stats=stats,rows=rows)

def run(tag,conditions,folder):
    arm=tag.split('-')[0]
    spec=M['inputs'][tag]
    sim=rec.yaml_file(rec.NATIVE/'configs/sim_benchmark.yaml')
    assert sim['Human']['policy']['name']=='orca'
    agent=load_agent(arm,spec,sim)
    smoke=folder!='results'
    for cond in conditions.split(','):
        scenes=list(M['windows']) if cond=='S6' else M['scenes']
        if smoke: scenes=['Univ' if cond=='S6' else 'circle_r4_h5']
        for scene in scenes:
            path=R/folder/cond/tag/(scene+'.json')
            path.parent.mkdir(parents=True,exist_ok=True)
            try:
                result=evaluate(arm,agent,sim,cond,scene,20 if smoke else 500)
                result.update(tag=tag,checkpoint_sha256=spec['sha'])
                with path.open('x') as f: json.dump(result,f,allow_nan=False)
                print(cond,tag,scene,result['stats'],flush=True)
            except Exception:
                error=traceback.format_exc()
                with path.with_suffix('.error').open('x') as f: f.write(error)
                print(cond,tag,scene,error,flush=True)
                if smoke: raise

if __name__=='__main__':
    run(*sys.argv[1:])

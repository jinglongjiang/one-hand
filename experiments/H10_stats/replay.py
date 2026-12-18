from archive import *
from p4.prototypes.kinematic_handoff import traj_record as rec
from p4.evaluation import SCENES
import torch,itertools,os
def checkpoint(a,s):
    if a=='B6k':return P/f'H7/sat6000/runs/B6k-s{s}/policy-6000.zip'
    if a=='maxcs':d=P/f'H5-results/laptop/runs/full-maxcs-s{s}'
    elif a in ('tscs','tsmax'):d=P/f'E-local/runs/full-{a}-s{s}'
    else:d=folder(a,s).with_name(folder(a,s).name[:-5])
    return d/read(d/'result.json')['final_checkpoint']
def align(obs,raw):
    stack=obs.copy().reshape(4,128)
    history=raw.sensor_mask[-4:]
    for frame,seen in zip(stack,[history[0]]*(4-len(history))+history):
        ids=np.flatnonzero(seen)
        assert len(ids)==int(frame[-20:].sum())
        h=frame[8:108].reshape(20,5)
        packed=h[:len(ids)].copy()
        h[:]=0; h[:,:2]=-100; h[ids]=packed
        frame[-20:]=0;frame[-20+ids]=1
    return stack.ravel()
@torch.no_grad()
def run(e,agent,scene,env,record,aligned):
    raw=env.unwrapped
    obs,_=env.reset(options=dict(phase='test',test_case=e['case'],rule=scene[1]))
    assert not raw.robot.visible and len(raw.humans)==scene[2]
    state=[[float(getattr(o,f)) for f in 'px py vx vy radius gx gy v_pref theta'.split()] for o in [raw.robot,*raw.humans]]
    assert hashlib.sha256(json.dumps(state,separators=(',',':')).encode()).hexdigest()==e['initial']
    start=min(map(int,e['partial']))
    drift=0.; first=None
    for t in range(100):
        if t<start:
            assert len(np.flatnonzero(raw.sensor_mask[-1]))==scene[2]
            action=record[t].astype(np.float32)
        else:
            x=align(obs,raw) if aligned else obs
            action=agent.policy._predict(torch.as_tensor(x,dtype=torch.float32)[None],deterministic=True).numpy()[0]
            action=np.clip(action,env.action_space.low,env.action_space.high)
            assert np.isfinite(action).all()
            if t<e['steps']:
                delta=float(abs(action-record[t]).max())
                if delta and first is None:first=t
                drift=max(drift,delta)
        obs,_,term,trunc,info=env.step(action)
        if term or trunc:
            flags=[info['reachgoal'],info['collision'],info['timeout']]
            assert sum(flags)==1
            return ['ReachGoal','Collision','Timeout'][flags.index(True)],t+1,drift,first
    raise ValueError('no terminal')
def main(smoke):
    torch.set_num_threads(1)
    events=read(Path('events.json'))
    # Include every partial episode. Only time-first arms carry person history.
    events.sort(key=lambda e:(e['arm']!=T,e['arm'],e['seed'],e['scene'],e['case']))
    target=next(e for e in events if e['arm']==T and e['seed']==102 and e['case']==10)
    dest=Path('replay.jsonl')
    old=[json.loads(l) for l in dest.read_text().splitlines()] if dest.exists() else []
    def key(e):return (e['arm'],e['seed'],e['scene'],e['case'])
    done={key(r) for r in old}
    assert len(done)==len(old) and done.issubset(map(key,events))
    items=[e for e in ([target] if smoke else events) if key(e) not in done]
    for (a,s),grp in itertools.groupby(items,lambda e:key(e)[:2]):
        rows=list(grp)
        ck=checkpoint(a,s)
        assert len(set(e['ck'] for e in rows))==1
        agent=rec.Learned(str(ck),rows[0]['ck'])
        for sc,group in itertools.groupby(rows,lambda e:e['scene']):
            scene=next(c for c in SCENES if c[0]==sc)
            d=folder(a,s)/'ppo'/sc/'0-500'
            assert sha(d/'traj.npz')==read(d/'completion.json')['sha256']['traj.npz']
            with np.load(d/'traj.npz') as z:actions=z['action']
            settings=rec.yaml_file(rec.NATIVE/'configs/sim_benchmark.yaml')
            settings['Sim'].update(human_range=[scene[2]],max_human_num=20,circle_radius=scene[3],square_width=scene[4])
            env=rec.PastObsStackingWrapper(rec.VisibleHumanMask(rec.FrozenSceneCrowdSim(settings,render_mode='train')),n_past=4)
            try:
                for e in group:
                    record=actions[e['case']]
                    base=run(e,agent,scene,env,record,False)
                    assert base[:2]==(e['outcome'],e['steps']) and base[2]==0,(key(e),base)
                    end,steps,delta,first=run(e,agent,scene,env,record,True)
                    r={k:e[k] for k in ('arm','seed','scene','case','steps','outcome','ck')}
                    r.update(original_error=base[2],aligned=end,aligned_steps=steps,first_change=first,max_action_delta=delta,swap=bool(e['current']))
                    with dest.open('a') as f:print(json.dumps(r),file=f)
                    done.add(key(e))
                    if smoke or end!=e['outcome']:print(r,flush=True)
            finally:env.close()
        print(a,s,len(rows),flush=True)
    if not smoke:assert len(done)==len(events)
if __name__=='__main__':main('--smoke' in sys.argv)

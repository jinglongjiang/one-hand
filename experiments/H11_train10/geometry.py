"""Check native circle feasibility before running any models. No retries or case substitution."""
import sys, math, json
import numpy as np
from p4.prototypes.kinematic_handoff import traj_record as rec

def covered(centers,r,v):
    # For each box, rule out all noisy ring points, or prove the whole box lies inside one exclusion disk.
    def check(x,y,h):
        dx,dy=abs(x),abs(y)
        a=h+v/2
        if math.hypot(max(0,dx-a),max(0,dy-a))>r+1e-10 or math.hypot(dx+a,dy+a)<r-1e-10:
            return True
        if any(math.hypot(abs(x-u)+h,abs(y-w)+h)<.8-1e-10 for u,w in centers):
            return True
        return h>1e-5 and all(check(x+i*h/2,y+j*h/2,h/2) for i in (-1,1) for j in (-1,1))
    return check(0,0,r+v)

assert covered([(0.,0.)],.5,.1) and not covered([(0.,0.)],1.,.1)
class Unresolved(Exception): pass
rand=np.random.random
def guarded():
    global calls
    calls+=1
    if calls%1500==1 and calls>1:
        ctx=sys._getframe(1).f_locals
        human=ctx['human']
        points=[p for a in [env.robot,*env.humans] for p in [(a.px,a.py),(a.gx,a.gy)]]
        assert human.radius==.3 and env.discomfort_dist==.2 and all(a.radius==.3 for a in [env.robot,*env.humans])
        if covered(points,r,human.v_pref):
            print(json.dumps(dict(radius=r,case_id=case,impossible_person=1+len(env.humans),speed=human.v_pref,centers=points)),flush=True)
            raise ValueError('no legal spawn')
        if calls>=6001:
            raise Unresolved
    return rand()
np.random.random=guarded
sim=rec.yaml_file(rec.NATIVE/'configs/sim_benchmark.yaml')
for r in map(int,sys.argv[1:]):
    sim['Sim'].update(human_range=[30], max_human_num=30,circle_radius=r)
    env=rec.FrozenSceneCrowdSim(sim,render_mode='train')
    try:
        for case in range(500):
            calls=0
            try:
                env.reset(options=dict(phase='test',test_case=case,rule='circle_crossing'))
            except Unresolved:
                if r==10: raise
                print(r,case,'unresolved, proof search only',flush=True)
                continue
            assert len(env.humans)==30
        if r==10:print(r,'all 500 x 30 feasible',flush=True)
    except ValueError as exc:
        if str(exc)!='no legal spawn': raise
    finally:
        env.close()

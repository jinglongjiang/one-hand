"""Check real resets against the declared scene and CS formula for each seed and stream."""
import importlib.util
import numpy as np
from prepare import *
from p4.prototypes.kinematic_handoff.run import yaml_file

for a,(base,n,f) in arms.items():
    module=importlib.util.spec_from_file_location('probe_env',source(a)/K/'env.py')
    env=importlib.util.module_from_spec(module)
    module.loader.exec_module(env)
    cfg=yaml_file(source(a)/SIM)
    for s in range(101,106):
        for offset in (10000,20000):
            stream=s*1000000+offset
            vec=env.make_train_env(cfg,seed=stream,**({} if a=='B' else {'start':'converge'}))
            raw=vec.envs[0].unwrapped
            try:
                for i in (0,1):
                    obs=vec.reset()
                    assert obs.shape==(1,4*(8+5*n)) and raw.case_counter['train']==stream+i+1
                    assert len(raw.humans)==n==raw.max_human_num and raw.circle_radius==4
                    assert not raw.robot.visible and raw.robot.py==-4 and raw.robot.gy==4
                    point=getattr(raw,'converge_point',None)
                    if not i or a=='B':
                        assert point is None
                        continue
                    rng=np.random.RandomState(stream+i+2000)
                    y=rng.uniform(-2*f,2*f)
                    v,b=raw.robot.v_max,raw.robot.a_max
                    d=y+4
                    t=(np.sqrt(2*d/b) if d<=v*v/(2*b) else v/b+(d-v*v/(2*b))/v)*1.6*rng.uniform(.8,1.2)
                    assert np.allclose(point,[0,y,t],rtol=0,atol=1e-12)
                    radii=[]
                    for h in raw.humans:
                        radius=np.hypot(h.px,h.py-y)
                        assert abs(radius-f*np.clip(h.v_pref*t,2,6))<1e-12
                        assert abs(h.px+h.gx)+abs(h.py+h.gy-2*y)<1e-12
                        radii.append(radius)
                print(a,s,stream,n,obs.shape,point,(min(radii),max(radii)) if point else None)
            finally:vec.close()
    with np.load(base/'smoke'/f'{a}-s101/expert_ilqr.npz') as archive:
        shape=archive['expert_observations'].shape
        print(a,'expert_observations',shape)
        assert shape[-1]==4*(8+5*n)

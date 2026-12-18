from copy import deepcopy
import hashlib, numpy as np
from p4.prototypes.kinematic_handoff.run import yaml_file,NATIVE
from p4.prototypes.kinematic_handoff.env import ConvergeStartCrowdSim
from p4.prototypes.kinematic_handoff.six_scenes import FrozenSceneCrowdSim
sim=yaml_file(NATIVE/'configs'/'sim_benchmark.yaml')
for scene in ('train','square'):
 cfg=deepcopy(sim)
 if scene=='square': cfg['Sim'].update(human_range=[20],max_human_num=20,circle_radius=4,square_width=10)
 env=(ConvergeStartCrowdSim if scene=='train' else FrozenSceneCrowdSim)(cfg,render_mode='train')
 if scene=='train': env.case_counter['train']=101010001
 obs,_=env.reset(options={'phase':'train' if scene=='train' else 'test','test_case':None if scene=='train' else 1000,'rule':'circle_crossing' if scene=='train' else 'square_crossing'})
 h=hashlib.sha256(); h.update(obs.tobytes())
 for _ in range(12):
  obs,reward,terminated,truncated,info=env.step(np.array([0.,0.],dtype=np.float32)); h.update(obs.tobytes()); h.update(np.array([reward],dtype=np.float64).tobytes())
  if terminated or truncated: break
 print(scene,h.hexdigest())
 env.close()

"""Check native human ORCA actions with and without the robot on identical resets."""
import numpy as np
from p4.prototypes.kinematic_handoff import traj_record as rec
from p4.evaluation import SCENES

sim = rec.yaml_file(rec.NATIVE/'configs'/'sim_benchmark.yaml')
scene = next(s for s in SCENES if s[0] == 'square_w10_h20')
sim['Robot']['common']['visible'] = True
sim['Sim'].update(human_range=[scene[2]], max_human_num=20, circle_radius=scene[3], square_width=scene[4])
env = rec.FrozenSceneCrowdSim(sim, render_mode='train')
changed = 0
try:
    for case in range(20):
        env.reset(options={'phase':'test', 'test_case':case, 'rule':scene[1]})
        for h in env.humans:
            others = [x.get_observable_state() for x in env.humans if x is not h]
            absent = np.asarray(h.act(others))
            present = np.asarray(h.act(others + [env.robot.get_observable_state()]))
            changed += np.linalg.norm(present - absent) > 1e-6
finally:
    env.close()
assert changed > 0
print('changed_actions=%d/400' % changed)

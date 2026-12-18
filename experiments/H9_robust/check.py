"""Pre-launch pairing, replay coverage and report edge cases. No policy evaluation."""
import json
import numpy as np
from pathlib import Path
import queue_chain as q
from evaluate import replay, rec
for cond in q.CONDS:
    q.gate(cond)
obj=json.loads((q.R/'smoke/S5/tsmaxcs-s101/circle_r4_h5.json').read_text())
obj['rows'][0]['initial_state_sha256']='0'*64
try:
    q.validate(obj,'S5','tsmaxcs-s101','circle_r4_h5',20)
except AssertionError:
    pass
else:
    raise AssertionError('Did not reject a wrong initial hash')
sim=rec.yaml_file(rec.NATIVE/'configs/sim_benchmark.yaml')
robot=rec.FrozenSceneCrowdSim(sim,render_mode='train').robot
for domain,windows in q.M['windows'].items():
    assert len({(w[0],w[1]) for w in windows})==len(windows)==500
    peak=0
    for case in range(500):
        route,traj,sha=replay(domain,case,robot)
        assert traj.shape[0]==101 and np.isfinite(traj[:,:,2:]).all()
        peak=max(peak,int(np.isfinite(traj[:,:,0]).sum(1).max()))
    print(domain,len(windows),peak,flush=True)
data={a:np.full((6,5,500),float(a!='tsmaxcs'),dtype=np.float32) for a in q.ARMS}
data['orca'][:]=0
data['B'][0]=0
data['mixed'][2,2]=np.nan
m=q.result_table('S6',data,q.scenes('S6'))
assert m['B']['extrapolation']['ci95_pp']==[100,100] and m['B']['circle_r4_h5']['ci95_pp']==[0,0]
assert 'Hotel' not in m['mixed'] and 'extrapolation' not in m['mixed'] and 'ETH' in m['mixed']
assert not q.robust_claim(m)
m['mixed']['extrapolation']={'ci95_pp':[0,2]}
assert not q.robust_claim(m)
m['mixed']['extrapolation']['ci95_pp'][0]=.001
assert q.robust_claim(m)
del m['mixed']['extrapolation']
test={'S6':dict(status='PARTIAL',metrics=m,errors={'mixed/Hotel':'fixture'},robust=False)}
json.dumps(test,allow_nan=False)
doc=q.markdown(test)
assert 'PARTIAL' in doc and 'mixed | Hotel | —' in doc and '稳健\n' not in doc and '100.000' in doc
print('PASS smoke gates, hash rejection, full window geometry, H7 10000-draw CI, partial reporting, strict lower bound')

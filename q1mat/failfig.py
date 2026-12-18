import csv, hashlib, json, sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
sys.path.insert(0, '/home/abc/.codex/skills/nature-figure/scripts')
from audit_panel_alignment import require_matplotlib_panel_alignment
from p4.evaluation import SCENES
from p4.prototypes.kinematic_handoff.run import NATIVE, yaml_file
from p4.prototypes.kinematic_handoff.traj_record import Learned, record_scene

P = Path('/home/abc/temp/paper4-transformer/p0')
OUT = P/'H7/failfig'
classes = ['C:early<=1s', 'C:trapped(no gap)', 'C:robot-driven', 'C:human-driven front', 'C:human-driven side/rear', 'T:detour']
labels = ['Early collision', 'No constant-control gap', 'Robot-driven collision', 'Human-driven front', 'Human-driven side/rear', 'Timeout: detour']
with (P/'H/fail/features.csv').open() as f:
    features = list(csv.DictReader(f))
run = P/'E-local/runs/full-tsmaxcs-s101'
checkpoint = run/json.loads((run/'result.json').read_text())['final_checkpoint']
sha = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
agent = Learned(str(checkpoint), sha, 'tsmax'); agent.label = 'tsmaxcs'
sim = yaml_file(NATIVE/'configs/sim_benchmark.yaml')
fig, axes = plt.subplots(2, 3, figsize=(10, 6.8), constrained_layout=True)
selection = []
for idx, (cls, label, ax) in enumerate(zip(classes, labels, axes.flat)):
    candidates = sorted((r for r in features if r['arm']=='arm' and r['seed']=='101' and r['cls']==cls), key=lambda r:(int(r['case']),r['scene']))
    if not candidates:
        ax.set_title(label+' (no case)'); ax.axis('off'); continue
    f = candidates[0]; scene, case = f['scene'], int(f['case'])
    spec = next(s for s in SCENES if s[0]==scene)
    origpath = P/f'E-local/runs/full-tsmaxcs-s101-eval/ppo/{scene}/0-500/cases.jsonl'
    orig = [json.loads(line) for line in origpath.read_text().splitlines()][case]
    assert orig['case_id']==case and orig['initial_state_sha256']==f['sha'] and orig['checkpoint_sha256']==sha
    dest = OUT/f'replay-{idx}'
    if dest.exists():
        rec = json.loads((dest/'cases.jsonl').read_text().strip())
        assert rec['scene']==scene and rec['case_id']==case
    else:
        rec = record_scene(agent, scene, spec, sim, [case], dest)[0]
    assert rec['initial_state_sha256']==orig['initial_state_sha256'] and rec['outcome']==orig['outcome']
    assert abs(rec['time']-orig['time'])<1e-5 and abs(rec['path_length']-orig['path_length'])<1e-5
    with np.load(dest/'traj.npz') as z:
        steps = int(z['steps'][0]); robot = z['robot'][0,:steps+1,:2]; humans = z['humans'][0,:steps+1,:spec[2],:2]; goal = z['robot'][0,0,5:7]
        for h in range(spec[2]):
            ax.plot(humans[:,h,0], humans[:,h,1], color='#c7cdcf', lw=.65)
        ax.plot(robot[:,0],robot[:,1],color='#bd6b41',lw=1.8)
        ax.scatter(*robot[0],marker='o',s=20,color='#394b59',zorder=3)
        ax.scatter(*robot[-1],marker='x',s=30,color='#a33d37',zorder=3)
        ax.scatter(*goal,marker='*',s=45,color='#56815c',zorder=3)
    ax.set_xlim(-9, 9); ax.set_ylim(-9, 9); ax.set_aspect('equal', adjustable='box'); ax.set_xlabel('x (m)'); ax.set_ylabel('y (m)')
    ax.set_title(f'{label}\n{scene}, case {case} | {rec["time"]:.2f} s', fontsize=9)
    selection.append({'class':cls,'scene':scene,'case':case,'candidates':len(candidates),'original':orig,'replay':rec})
fig.legend(handles=[Line2D([0],[0],color='#c7cdcf',label='Human paths'),Line2D([0],[0],color='#bd6b41',label='Robot path'),Line2D([0],[0],marker='o',color='#394b59',ls='',label='Start'),Line2D([0],[0],marker='*',color='#56815c',ls='',label='Goal'),Line2D([0],[0],marker='x',color='#a33d37',ls='',label='End')], loc='outside lower center',ncol=5,frameon=False)
require_matplotlib_panel_alignment(fig,json_out=OUT/'alignment.json')
fig.savefig(OUT/'failure-trajectories.png',dpi=300)
(OUT/'selected-cases.json').write_text(json.dumps(selection,indent=2)+'\n')

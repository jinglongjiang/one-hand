import hashlib
import sys
import json
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
sys.path.insert(0, '/home/abc/.codex/skills/nature-figure/scripts')
from audit_panel_alignment import require_matplotlib_panel_alignment
matplotlib.rcParams.update({'font.family': 'DejaVu Sans', 'svg.fonttype': 'none', 'pdf.fonttype': 42})
from p4.evaluation import SCENES
from p4.prototypes.kinematic_handoff.run import yaml_file, NATIVE
from p4.prototypes.kinematic_handoff.traj_record import Learned, record_scene

P = Path('/home/abc/temp/paper4-transformer/p0')
OUT = P / 'H/figs'
MECH = P / 'H/mech'
COLORS = {'mother_st_mean': '#606b78', 'ts_mean': '#c16a38'}

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def data(run, scene):
    files = sorted((run/'ppo'/scene).glob('*/cases.jsonl'))
    rows = [json.loads(line) for f in files for line in f.read_text().splitlines()]
    rows.sort(key=lambda r: r['case_id'])
    assert [r['case_id'] for r in rows] == list(range(500))
    return rows


def mechanism():
    a = pd.read_csv(MECH/'A_per_seed.csv')
    old = pd.read_csv(MECH/'B_per_state.csv')
    new = pd.read_csv(MECH/'B500/per_state.csv')
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.2))
    for family, label in [('mother_st_mean', 'st (mother)'), ('ts_mean', 'ts')]:
        x = a[a.family == family].pivot(index='run', columns='n_people', values='act_infl_clip')
        y = x.div(x[2], axis=0)[[2,3,6,11,16]]
        axes[0].errorbar(y.columns, y.mean(), yerr=y.std().fillna(0), color=COLORS[family], marker='o', capsize=2, label=label)
        x = pd.concat([old[(old.family==family)&old.scene.isin(['circle_r4_h5','circle_r4_h10'])], new[new.family==family]])
        x = x.groupby(['run','scene']).act_infl_clip.mean().unstack()
        cols = ['circle_r4_h5','circle_r4_h10','square_w10_h20','square_w14_h20']
        y = x[cols].div(x['circle_r4_h5'], axis=0)
        axes[1].errorbar(range(4), y.mean(), yerr=y.std().fillna(0), color=COLORS[family], marker='o', capsize=2, label=label)
    axes[0].set(xlabel='People (1 near + distant)', ylabel='Influence / 2-person influence', title='Controlled states')
    axes[1].set(xlabel='Scenario (people)', ylabel='Influence / 5-person influence', title='Real states')
    axes[1].set_xticks(range(4), ['Circle 5','Circle 10','Square 20\nw10','Square 20\nw14'])
    for ax in axes:
        ax.axhline(1, color='#aaaaaa', lw=.7, ls='--'); ax.spines[['top','right']].set_visible(False)
    axes[0].legend(frameon=False)
    fig.tight_layout(); require_matplotlib_panel_alignment(fig, json_out=OUT/'figure-A-alignment.json'); fig.savefig(OUT/'figure-A.png', dpi=300); plt.close(fig)


def select_trajectories():
    selections, reports = [], []
    for scene in ('circle_r6_h12', 'square_w10_h20'):
        pairs, excess = [], []
        for seed in range(101, 106):
            paths = [P/f'B/results-full/runs/full-s{seed}', P/f'E-local/runs/full-tsmaxcs-s{seed}']
            evals = [data(p.parent/(p.name+'-eval'), scene) for p in paths]
            for run, rows in zip(paths, evals):
                checkpoint = run/json.loads((run/'result.json').read_text())['final_checkpoint']
                assert {x['checkpoint_sha256'] for x in rows} == {digest(checkpoint)}
            files = sorted((paths[1].parent/(paths[1].name+'-eval')/'ppo'/scene).glob('*/traj.npz'))
            starts = []
            for f in files:
                with np.load(f) as arr:
                    starts.extend(arr['robot'][:, 0, :].copy())
            assert len(starts) == len(evals[1]) == 500
            for b, t, robot in zip(*evals, starts):
                assert b['case_id'] == t['case_id'] and b['initial_state_sha256'] == t['initial_state_sha256']
                detour = t['path_length'] - np.linalg.norm(robot[:2] - robot[5:7])
                if t['outcome'] == 'ReachGoal':
                    excess.append(detour)
                pairs.append((seed, b['case_id'], b, t, paths, detour))
        assert len(pairs) == 2500 and excess
        matched = [p for p in pairs if p[2]['outcome'] == 'Collision' and p[3]['outcome'] == 'ReachGoal']
        valid = [p for p in matched if p[2]['time'] >= 3 and p[2]['path_length'] >= 2]
        counts = []
        for lo, hi in ((.4, .6), (.25, .75)):
            low, high = np.quantile(excess, [lo, hi])
            candidates = [p for p in valid if low <= p[5] <= high]
            counts.append(len(candidates))
            if candidates:
                break
        assert candidates, (scene, 'no candidate at 25–75%', counts)
        chosen = candidates[0]
        selections.append((scene, chosen[:5]))
        reports.append(f"- {scene}：B 碰撞且 tsmaxcs 成功 {len(matched)}/2500（{len(matched)/25:.2f}%），这些局的 tsmaxcs 路径中位数 {np.median([p[3]['path_length'] for p in matched]):.3f} m；40%–60% 候选 {counts[0]} 局" + (f"，无候选，放宽到 25%–75% 后 {counts[1]} 局" if len(counts) == 2 else "，未放宽") + f"；实际分位边界 [{low:.6f}, {high:.6f}] m，选中 s{chosen[0]} case {chosen[1]}，绕行差 {chosen[5]:.6f} m。")
    readme = OUT/'README.md'
    text = readme.read_text()
    marker = '\n## 图 B 第二版统计结果\n'
    text = text.split(marker)[0]
    readme.write_text(text + marker + '\n' + '\n'.join(reports) + '\n')
    return selections


def trajectories():
    selections = select_trajectories()
    for name in ('figure-B.png', 'selected-cases.json'):
        old = OUT/name
        archive = OUT/(old.stem + '-v1' + old.suffix)
        if not archive.exists():
            old.rename(archive)
    (OUT/'selected-cases.json').write_text(json.dumps([{'scene':sc,'seed':c[0],'case':c[1], 'B':c[2], 'tsmaxcs':c[3]} for sc,c in selections], indent=2)+'\n')
    fig, axes = plt.subplots(2,2,figsize=(7.2,7.2))
    sim = yaml_file(NATIVE/'configs'/'sim_benchmark.yaml')
    for row, (scene, (seed, case, b, t, paths)) in enumerate(selections):
        spec = next(s for s in SCENES if s[0]==scene)
        for col, (run, orig, arm, label) in enumerate(zip(paths, (b,t), ('mean','tsmax'), ('B','tsmaxcs'))):
            checkpoint = run/json.loads((run/'result.json').read_text())['final_checkpoint']
            agent = Learned(str(checkpoint), digest(checkpoint), arm); agent.label = label
            dest = OUT/f'replay-v2-{row}-{col}'
            rec = record_scene(agent, scene, spec, sim, [case], dest)[0]
            assert rec['initial_state_sha256']==orig['initial_state_sha256'] and rec['outcome']==orig['outcome']
            assert abs(rec['path_length']-orig['path_length']) < 1e-5 and abs(rec['time']-orig['time']) < 1e-5
            arr = np.load(dest/'traj.npz'); steps = int(arr['steps'][0])
            robot = arr['robot'][0,:steps+1,:2]; humans = arr['humans'][0,:steps+1,:,:2]
            ax = axes[row,col]
            for h in range(spec[2]):
                ax.plot(humans[:,h,0],humans[:,h,1], color='#c3c9cc', lw=.6, alpha=.65)
                ax.scatter(*humans[0,h], s=5, color='#aeb6ba')
            ax.plot(robot[:,0],robot[:,1],color=('#606b78' if col==0 else '#c16a38'),lw=2)
            ax.scatter(*robot[0],marker='o',s=28,color='#2c3e50',zorder=3)
            ax.scatter(*robot[-1],marker='x' if orig['outcome']=='Collision' else 'o',s=35,color='#a33731' if orig['outcome']=='Collision' else '#c16a38',zorder=3)
            ax.scatter(*arr['robot'][0,0,5:7],marker='*',s=60,color='#507c56',zorder=3)
            ax.set_aspect('equal', adjustable='box'); lim = 7 if row == 0 else 6; ax.set_xlim(-lim,lim); ax.set_ylim(-lim,lim)
            ax.set_title(f"{scene} | {label} | s{seed}, case {case}\n{orig['outcome']} | {orig['path_length']:.2f} m | {orig['time']:.1f} s", fontsize=8)
            ax.set_xlabel('x (m)'); ax.set_ylabel('y (m)')
    fig.legend(handles=[Line2D([0],[0],color='#c3c9cc',label='Human paths'), Line2D([0],[0],marker='o',color='#2c3e50',linestyle='',label='Start'), Line2D([0],[0],marker='*',color='#507c56',linestyle='',label='Goal'), Line2D([0],[0],marker='x',color='#a33731',linestyle='',label='Collision')], loc='lower center', ncol=4, frameon=False, fontsize=8); fig.tight_layout(rect=(0,.04,1,1)); require_matplotlib_panel_alignment(fig, json_out=OUT/'figure-B-alignment.json'); fig.savefig(OUT/'figure-B.png', dpi=300); plt.close(fig)

if __name__ == '__main__':
    OUT.mkdir(exist_ok=True, parents=True)
    trajectories()

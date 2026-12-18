"""Freeze H7 inputs (with original DS-RNN), 5C references and replay routes."""
import json, hashlib, sys
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
R = Path(__file__).resolve().parent
P = R.parents[1]
sys.path.insert(0, str(P/'H7/responsive/src/scripts/responsive'))
import chain as h7
F = Path('/home/abc/temp/repro2/onesided/frozen')
GROUPS = {'ETH':['biwi_eth'], 'Hotel':['biwi_hotel'], 'Univ':['students001','students003'],
          'Zara1':['crowds_zara01'], 'Zara2':['crowds_zara02']}

def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

def paths(a, s, scene):
    if a != 'dsrnn':
        return h7.paths(a, s, scene)
    run = P/f'H6/opponents3-runs/dsrnn-s{s}'
    r = json.loads((run/'result.json').read_text())
    assert (r['seed'],r['pooling'],r['start'],r['status']) == (s,'dsrnn','circle','COMPLETED')
    return P/'H6/opponents3-src', run/r['final_checkpoint'], P/f'H6/auto-chain/results/dsrnn-s{s}-eval/ppo/{scene}/0-500'

def references():
    inputs, initial = {}, {}
    for arm in h7.ARMS:
        for seed in (h7.SEEDS if arm != 'orca' else [101]):
            tag = f'{arm}-s{seed}'
            for k, scene in enumerate(h7.SCENES):
                src, ck, base = paths(arm,seed,scene)
                check = json.loads((base/'completion.json').read_text())
                file = base/'cases.jsonl'
                assert check['status']=='COMPLETED' and check['sha256']['cases.jsonl']==sha(file)
                rows = [json.loads(x) for x in file.read_text().splitlines()]
                if k==0:
                    inputs[tag] = dict(src=str(src), ck=str(ck) if ck else None, sha=sha(ck) if ck else None,
                                       five=[r['outcome'] for r in rows])
                assert len(rows)==500 and all(r['case_id']==i and r['scene']==scene and
                    r['outcome'] in ('ReachGoal','Collision','Timeout') and
                    r['checkpoint_sha256']==inputs[tag]['sha'] for i,r in enumerate(rows)), (tag,scene)
                ids=[r['initial_state_sha256'] for r in rows]
                assert initial.setdefault(scene, ids)==ids
    assert len(inputs)==31
    return dict(inputs=inputs, initial=initial, scenes=h7.SCENES, arms=h7.ARMS)

# Isolate Recording's geometry from the unrelated CrowdSim package of the replay project.
class Recording:
    def __init__(self, path):
        rows = np.loadtxt(path)
        if rows.ndim != 2 or rows.shape[1] != 4 or not np.isfinite(rows).all():
            raise ValueError(f'Invalid trajectory table: {path}')
        frame, person = rows[:, :2].T
        self.first_frame = int(frame.min())
        slots = (frame - self.first_frame) / 10
        if not np.equal(slots, slots.astype(int)).all() or not np.equal(person, person.astype(int)).all():
            raise ValueError(f'Invalid frame or ID: {path}')
        slots = slots.astype(int)
        ids, col = np.unique(person, return_inverse=True)
        self.xy = np.full((slots.max() + 1, len(ids), 2), np.nan)
        if len(np.unique(slots * len(ids) + col)) != len(rows):
            raise ValueError(f'Duplicate frame and person: {path}')
        self.xy[slots, col] = rows[:, 2:]
        self.cal_end = len(self.xy) // 5
        self.val_start = 4 * len(self.xy) // 5
        # Build static geometry exclusively from the prefix, before any replay window.
        prefix = self.xy[:self.cal_end]
        motion = np.diff(prefix, axis=0).reshape(-1, 2)
        motion = motion[np.isfinite(motion[:, 0])]
        _, axes = np.linalg.eigh(motion.T @ motion)
        self.flow = axes[:, 1]
        # Pick a measured endpoint in each cell, stable by pedestrian ID then time.
        foot = prefix.transpose(1, 0, 2).reshape(-1, 2)
        foot = foot[np.isfinite(foot[:, 0])]
        _, first = np.unique(np.floor(foot / 0.5), axis=0, return_index=True)
        self.points = foot[first]
        side = (self.points - np.median(foot, axis=0)) @ axes[:, 0]
        i, j = np.triu_indices(len(self.points), 1)
        delta = self.points[j] - self.points[i]
        length = np.linalg.norm(delta, axis=1)
        cross = ((side[i] * side[j] < 0) & (length >= 8) & (length <= 10)
                 & (np.abs(delta @ self.flow) <= np.cos(np.pi / 4) * length))
        i, j, delta = i[cross], j[cross], delta[cross]
        probes = self.points[i, None] + np.linspace(0, 1, 19)[None, :, None] * delta[:, None]
        supported = np.max(cKDTree(foot).query(probes)[0], axis=1) <= 1
        a, b = i[supported], j[supported]
        if not len(a):
            raise ValueError(f'No supported 8–10 m cross-flow route in {path}')
        self.routes = np.column_stack((np.r_[a, b], np.r_[b, a]))

def routes():
    rng=np.random.default_rng(20261216)
    known={line.split()[0]:line.split()[1] for line in (F/'data/sources.tsv').read_text().splitlines()}
    windows, counts = {}, {}
    for domain, files in GROUPS.items():
        rows=[]
        counts[domain]={}
        for name in files:
            file=F/f'data/{name}.txt'
            assert sha(file)==known[f'data/{name}.txt']
            rec=Recording(file)
            slots=[]
            for slot in rng.permutation(np.arange(rec.cal_end,len(rec.xy)-63)):
                xy=rec.xy[slot]
                xy=xy[np.isfinite(xy[:,0])]
                valid=np.ones(len(rec.points),bool) if not len(xy) else cKDTree(xy).query(rec.points)[0]>=.6
                choices=np.flatnonzero(valid[rec.routes[:,0]])
                if not len(choices):
                    continue
                route=int(rng.choice(choices))
                start,goal=rec.points[rec.routes[route]]
                rows.append([name,int(slot),int(rec.first_frame+10*slot),route,start.tolist(),goal.tolist()])
                slots.append(int(slot))
                if len(slots)==500//len(files):
                    break
            assert len(set(slots))==500//len(files)
            end=-1
            independent=[]
            for slot in sorted(slots):
                if slot>=end:
                    independent.append(slot)
                    end=slot+63
            counts[domain][name]=dict(unique=len(slots),nonoverlap=len(independent),slots=independent,sha=sha(file))
        windows[domain]=rows
    return windows,counts

if __name__=='__main__':
    result=references()
    result['windows'],result['counts']=routes()
    with (R/'inputs.json').open('x') as f:
        json.dump(result,f,allow_nan=False)
    print(len(result['inputs']),sha(R/'inputs.json'),{d:sum(x['nonoverlap'] for x in v.values()) for d,v in result['counts'].items()})

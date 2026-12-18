"""Correlate mechanism measures (A_per_seed.csv, B_per_state.csv) with each run's extrapolation success.
ext_S = mean ReachGoal % over the 5 ext scenes (500 cases each), read as D/judge.py rates() does; the eval's
checkpoint_sha256 is checked against the final checkpoint the mechanism script loaded."""
import hashlib, json, sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import pearsonr, spearmanr
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

D = Path(__file__).parent
sys.path.insert(0, str(D))
from mech import RUNS  # noqa: E402  (same model list the measurements used)

EXT = ['square_w10_h10', 'circle_r4_h10', 'square_w10_h20', 'circle_r6_h12', 'square_w14_h20']; C5 = 'circle_r4_h5'


def rates(run):
    ck = run / json.loads((run / 'result.json').read_text())['final_checkpoint']
    sha = hashlib.sha256(ck.read_bytes()).hexdigest()
    out = {}
    for sc in [C5] + EXT:
        rows = [json.loads(l) for f in sorted((run.parent / f'{run.name}-eval' / 'ppo' / sc).glob('*/cases.jsonl')) for l in open(f)]
        assert len(rows) == 500, (run, sc, len(rows))
        assert {r['checkpoint_sha256'] for r in rows} == {sha}, (run, sc, 'eval checkpoint != final checkpoint')
        out[sc] = {o: sum(r['outcome'] == o for r in rows) / 5 for o in ('ReachGoal', 'Collision', 'Timeout')}
    m = lambda o: sum(out[s][o] for s in EXT) / len(EXT)
    return dict(ext_S=m('ReachGoal'), ext_C=m('Collision'), ext_T=m('Timeout'), c5_S=out[C5]['ReachGoal'])


A, B = pd.read_csv(D / 'A_per_seed.csv'), pd.read_csv(D / 'B_per_state.csv')
rows = []
for fam, runs in RUNS.items():
    for run in runs:
        a = A[(A.family == fam) & (A.run == run.name)].set_index('k')
        b = B[(B.family == fam) & (B.run == run.name)].groupby('scene').act_infl_clip.mean()
        assert len(a) == 6 and len(b) == 3, (fam, run)
        rows.append(dict(family=fam, run=run.name, A_val_ret=a.val_infl[15] / a.val_infl[1],
                         A_act_ret=a.act_infl_clip[15] / a.act_infl_clip[1],
                         B_ratio_20_5=b['square_w10_h20'] / b['circle_r4_h5'], **rates(run)))
T = pd.DataFrame(rows)
T.to_csv(D / 'corr.csv', index=False)
MECH = ['A_val_ret', 'A_act_ret', 'B_ratio_20_5']
lines = ['# 机理量与外推成功率的相关', '', 'ext_S = 5 个外推场景 ReachGoal% 均值（各 500 局）；机理量见 README。'
         ' 评测 checkpoint_sha256 已核对等于测量所用的最终权重。', '',
         '| 样本 | 机理量 | n | Pearson r (p) | Spearman ρ (p) |', '|---|---|---|---|---|']
for name, sub in (('全部', T), ('去掉母体', T[T.family != 'mother_st_mean'])):
    for m in MECH:
        r, pr = pearsonr(sub[m], sub.ext_S); s, ps = spearmanr(sub[m], sub.ext_S)
        lines.append(f'| {name} | {m} | {len(sub)} | {r:+.3f} ({pr:.3f}) | {s:+.3f} ({ps:.3f}) |')
fm = T.groupby('family')[MECH + ['ext_S']].mean()
lines += ['', '## 家族均值', '', '| family | ' + ' | '.join(MECH + ['ext_S']) + ' |', '|' + '---|' * (len(MECH) + 2)]
lines += [f'| {f} | ' + ' | '.join(f'{v:.3f}' for v in r) + ' |' for f, r in fm.iterrows()]
lines += ['', '## 每个 run', '', '| family | run | ' + ' | '.join(MECH + ['ext_S', 'ext_C', 'c5_S']) + ' |', '|' + '---|' * (len(MECH) + 5)]
lines += [f'| {r.family} | {r.run} | ' + ' | '.join(f'{r[c]:.3f}' for c in MECH + ['ext_S', 'ext_C', 'c5_S']) + ' |' for _, r in T.iterrows()]
(D / 'corr.md').write_text('\n'.join(lines) + '\n')

fig, ax = plt.subplots(1, 3, figsize=(13, 3.8))
for fam, g in T.groupby('family', sort=False):
    for a, m in zip(ax, MECH):
        a.scatter(g[m], g.ext_S, label=fam, s=28)
for a, m in zip(ax, MECH):
    r, _ = pearsonr(T[m], T.ext_S); s, _ = spearmanr(T[m], T.ext_S)
    a.set_xlabel(m); a.set_title(f'all n={len(T)}: r={r:+.2f}, rho={s:+.2f}', fontsize=10)
ax[0].set_ylabel('ext success % (5 scenes x 500)'); ax[0].legend(fontsize=7)
fig.tight_layout(); fig.savefig(D / 'corr.png', dpi=130)
print('\n'.join(lines))

"""Aggregate A_per_seed.csv / B_per_state.csv into results.md, A_summary.csv, B_summary.csv and A_influence.png."""
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

D = Path(__file__).parent
A, B = pd.read_csv(D / 'A_per_seed.csv'), pd.read_csv(D / 'B_per_state.csv')
ORDER = ['mother_st_mean', 'ts_mean', 'maxcs_st_max', 'tsmax', 'tsmaxcs', 'tssmax']
def md(t):  # pandas to_markdown needs tabulate, absent in this venv
    t = t.reset_index()
    return '\n'.join(['| ' + ' | '.join(map(str, t.columns)) + ' |', '|' + '---|' * len(t.columns)]
                     + ['| ' + ' | '.join(map(str, r)) + ' |' for r in t.itertuples(index=False)])


ms = lambda x: f'{x.mean():.3f}±{x.std(ddof=1) if len(x) > 1 else 0:.3f}'

# A: per k mean±sd over seeds, plus retention = metric(k=15)/metric(k=1) per seed
sumA = A.groupby(['family', 'k']).agg(seeds=('run', 'nunique'), act=('act_infl', 'mean'), act_sd=('act_infl', 'std'),
                                      actc=('act_infl_clip', 'mean'), val=('val_infl', 'mean'), val_sd=('val_infl', 'std'),
                                      feat=('feat_infl', 'mean'), shift=('feat_shift_vs_k0', 'mean')).reset_index()
sumA.to_csv(D / 'A_summary.csv', index=False)
lines = ['# 稀释机理测量结果', '', '## A 受控加人（危险者影响力，均值±标准差，跨种子）', '']
for metric, name in (('act_infl', '动作均值差 ||Δa||（未裁剪）'), ('act_infl_clip', '动作差（裁剪到动作界）'),
                     ('val_infl', '价值差 |ΔV|'), ('feat_infl', '特征相对变化 ||Δf||/||f||'),
                     ('feat_shift_vs_k0', '加人后特征相对 k=0 的漂移（含危险者）')):
    t = A.groupby(['family', 'k'])[metric].apply(ms).unstack('k').reindex(ORDER)
    r = A.pivot_table(index=['family', 'run'], columns='k', values=metric)
    if metric != 'feat_shift_vs_k0':
        t['保留率 k15/k1'] = (r[15] / r[1]).groupby('family').apply(ms).reindex(ORDER)
    lines += [f'### {name}', '', md(t), '']
# B: per scene (people count); also a distance-matched subset
B['dbin'] = pd.cut(B.nearest_dist, [0, 1.0, 1.5, 2.5, 99])
per_seed = B.groupby(['family', 'run', 'scene'])[['act_infl', 'act_infl_clip', 'val_infl', 'feat_infl']].mean().reset_index()
per_seed.to_csv(D / 'B_summary.csv', index=False)
lines += ['## B 真实状态：删去最近行人的影响（每种子先对状态平均，再跨种子均值±标准差）', '',
          '状态数（每模型相同）：' + ', '.join(f'{s}={n}' for s, n in B[(B.family == ORDER[0]) & (B.run == B.run.iloc[0])].groupby('scene').size().items()),
          '', '最近行人距离均值：' + ', '.join(f'{s}={v:.2f} m' for s, v in B[B.family == ORDER[0]].groupby('scene').nearest_dist.mean().items()), '']
for metric in ('act_infl', 'act_infl_clip', 'val_infl', 'feat_infl'):
    t = per_seed.groupby(['family', 'scene'])[metric].apply(ms).unstack('scene').reindex(ORDER)
    lines += [f'### {metric}', '', md(t), '']
sub = B[(B.nearest_dist >= 0.8) & (B.nearest_dist < 1.6)]
t = sub.groupby(['family', 'run', 'scene']).act_infl.mean().groupby(['family', 'scene']).apply(ms).unstack('scene').reindex(ORDER)
n = sub[sub.family == ORDER[0]].groupby('scene').size() // sub[sub.family == ORDER[0]].run.nunique()
lines += ['### act_infl，只取最近行人距离 0.8–1.6 m 的状态（距离匹配）', '', 'n=' + n.to_dict().__repr__(), '', md(t), '']
(D / 'results.md').write_text('\n'.join(lines) + '\n')

fig, ax = plt.subplots(1, 3, figsize=(13, 3.8))
for fam in ORDER:
    g = A[A.k > 0].groupby('k')
    for i, m in enumerate(('act_infl', 'val_infl', 'feat_infl')):
        s = A[(A.family == fam) & (A.k > 0)].groupby('n_people')[m]
        ax[i].errorbar(s.mean().index, s.mean(), yerr=s.std(), label=fam, marker='o', capsize=2)
for a, t in zip(ax, ('action-mean change', '|value change|', 'relative feature change')):
    a.set_xscale('log'); a.set_xticks([2, 3, 6, 11, 16], ['2', '3', '6', '11', '16']); a.minorticks_off(); a.set_xlabel('people in view (1 danger + k far)'); a.set_title(f'danger influence: {t}')
ax[0].legend(fontsize=8)
fig.tight_layout(); fig.savefig(D / 'A_influence.png', dpi=130)
print('\n'.join(lines))

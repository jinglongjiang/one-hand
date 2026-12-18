"""Crowd-size curve (square_w14_h<N>): success/collision/timeout per group, N and seed; PNG of success vs N.

usage: python summarize.py [out.png]   (default p0/H/scale/scale-success.png)
A cell counts only when it has all 500 cases; missing/partial cells print as '-' and are left out of means.
Error bars: sample std (ddof=1) over the seeds present.
"""
import json
import sys
from pathlib import Path

import numpy as np

P0 = Path('/home/abc/temp/paper4-transformer/p0')
SEEDS = (101, 102, 103, 104, 105)
NS = (5, 10, 15, 20, 25, 30)
GROUPS = {  # label -> eval dir pattern
    'mother': P0 / 'B/results-full/runs/full-s{s}-scale-eval',
    'mother + nearest-5': P0 / 'B/results-full/runs/full-s{s}-scale-trunc5-eval',
    'tsmaxcs': P0 / 'E-local/runs/full-tsmaxcs-s{s}-scale-eval',
}
OUTCOMES = ('ReachGoal', 'Collision', 'Timeout')


def rates(group, seed, n):
    f = Path(str(GROUPS[group]).format(s=seed)) / f'ppo/square_w14_h{n}/0-500/cases.jsonl'
    if not (f.parent / 'completion.json').exists():
        return None
    rows = [json.loads(line) for line in open(f)]
    assert len(rows) == 500 and sorted(r['case_id'] for r in rows) == list(range(500)), f
    return np.array([np.mean([r['outcome'] == o for r in rows]) for o in OUTCOMES])


def main():
    out = Path(sys.argv[1]) if len(sys.argv) > 1 else P0 / 'H/scale/scale-success.png'
    table = {g: {n: {s: rates(g, s, n) for s in SEEDS} for n in NS} for g in GROUPS}
    print(f"{'group':20s} {'N':>3s} {'k':>2s}  {'S':>6s} {'C':>6s} {'T':>6s}   per-seed S/C/T")
    for g in GROUPS:
        for n in NS:
            got = {s: r for s, r in table[g][n].items() if r is not None}
            mean = np.mean(list(got.values()), 0) if got else [np.nan] * 3
            per = ' '.join('-' if r is None else '/'.join(f'{x:.3f}' for x in r) for r in table[g][n].values())
            print(f'{g:20s} {n:3d} {len(got):2d}  {mean[0]:6.3f} {mean[1]:6.3f} {mean[2]:6.3f}   {per}')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(5.2, 3.6), dpi=200)
    for (g, color, marker) in zip(GROUPS, ('#257de0', '#f47230', '#00b894'), ('o', 's', '^')):
        xs, ms, sd = [], [], []
        for n in NS:
            v = [r[0] for r in table[g][n].values() if r is not None]
            if v:
                xs.append(n); ms.append(np.mean(v)); sd.append(np.std(v, ddof=1) if len(v) > 1 else 0.)
        if xs:
            ax.errorbar(xs, ms, yerr=sd, color=color, marker=marker, ms=5, lw=1.6, capsize=3, label=g)
    ax.set_xlabel('people in square_w14 scene')
    ax.set_ylabel('success rate')
    ax.set_xticks(NS)
    ax.set_ylim(0, 1)
    ax.grid(axis='y', color='#e6e6e6', lw=0.6)
    for side in ('top', 'right'):
        ax.spines[side].set_visible(False)
    ax.legend(frameon=False, fontsize=7, loc='lower left')
    fig.tight_layout()
    fig.savefig(out)
    print('png ->', out)


if __name__ == '__main__':
    main()

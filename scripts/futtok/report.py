"""Compute pre-registered paired success, collision and timeout differences."""
import argparse
import json
from pathlib import Path

SCENES = ('circle_r4_h5', 'square_w10_h10', 'circle_r4_h10', 'square_w10_h20', 'circle_r6_h12', 'square_w14_h20')
METRICS = ('success', 'collision', 'timeout')


def make_report(root, arms):
    root = Path(root)
    rows, result = {}, {'arms':{}, 'comparisons':{}, 'criteria':'criteria.json'}
    lines = ['# Future token development smoke', '', 'Three paired seeds, six scenes, cases 1000–1099.', '',
             '| Arm | Seed | Scene | Success | Collision | Timeout |', '|---|---:|---|---:|---:|---:|']
    for arm in ['tsmaxcs'] + arms:
        result['arms'][arm] = {}
        for seed in (101, 102, 103):
            for scene in SCENES:
                data = json.loads((root/'eval'/f'{arm}-s{seed}'/f'{scene}.json').read_text())['rows']
                if [x['case_id'] for x in data] != list(range(1000, 1100)) or any(x['outcome'] not in METRICS for x in data):
                    raise ValueError(f'Incomplete {arm} {seed} {scene}')
                rows[arm,seed,scene] = data
                counts = {m:sum(x['outcome']==m for x in data) for m in METRICS}
                result['arms'][arm][f'{seed}:{scene}'] = counts
                lines.append(f"| {arm} | {seed} | {scene} | {counts['success']} | {counts['collision']} | {counts['timeout']} |")
    for arm in arms:
        diffs = {}; per_seed = []
        for scene in SCENES:
            by_metric = {m:[] for m in METRICS}; case_deltas = {}
            for seed in (101,102,103):
                a,b = rows[arm,seed,scene], rows['tsmaxcs',seed,scene]
                if [r['initial_state_sha256'] for r in a] != [r['initial_state_sha256'] for r in b]:
                    raise ValueError('Paired scene initial state mismatch')
                case_deltas[str(seed)] = [{m:int(x['outcome']==m)-int(y['outcome']==m) for m in METRICS}
                                          for x,y in zip(a,b)]
                for m in METRICS:
                    by_metric[m].append(sum((x['outcome']==m)-(y['outcome']==m) for x,y in zip(a,b)))
            diffs[scene] = {m:sum(v)/3 for m,v in by_metric.items()}
            diffs[scene]['per_seed_pp'] = by_metric
            diffs[scene]['case_deltas'] = case_deltas
        for i in range(3):
            per_seed.append(sum(diffs[s]['per_seed_pp']['success'][i] for s in SCENES[1:])/5)
        extrap = sum(per_seed)/3
        circle = diffs[SCENES[0]]['success']
        promoted = extrap >= 3 and circle >= -3 and sum(x > 0 for x in per_seed) >= 2
        result['comparisons'][arm] = {'scene_delta_pp':diffs,'extrap_success_delta_pp':extrap,
                                      'five_c_success_delta_pp':circle,'seed_extrap_delta_pp':per_seed,
                                      'promoted':promoted}
        lines += ['', f"## {arm} − tsmaxcs", '', f'Extrapolation {extrap:+.2f} pp; 5C {circle:+.2f} pp; '
                  f'per-seed {per_seed}; promoted: {promoted}.', '',
                  '| Scene | Success Δ pp | Collision Δ pp | Timeout Δ pp |', '|---|---:|---:|---:|']
        for s in SCENES:
            d = diffs[s]
            lines.append(f"| {s} | {d['success']:+.2f} | {d['collision']:+.2f} | {d['timeout']:+.2f} |")
    if 'histlong' in arms:
        for arm in ('futcv','futlearn'):
            if arm in arms:
                d = result['comparisons'][arm]['extrap_success_delta_pp'] - result['comparisons']['histlong']['extrap_success_delta_pp']
                result['comparisons'][arm]['vs_histlong_extrap_success_delta_pp'] = d
                lines += ['', f'{arm} − histlong extrapolation: {d:+.2f} pp (record only).']
    result['promoted'] = any(x['promoted'] for x in result['comparisons'].values())
    (root/'verdict.json').write_text(json.dumps(result, indent=2, allow_nan=False)+'\n')
    (root/'summary.md').write_text('\n'.join(lines)+'\n')
    return result


if __name__ == '__main__':
    p = argparse.ArgumentParser(); p.add_argument('root'); p.add_argument('arms', nargs='+')
    a = p.parse_args(); make_report(a.root, a.arms)

"""Shared six-scene loop; adapters supply episodes and preserve environment semantics."""

import math
import time

SCENES = (
    ('circle_r4_h5', 'circle_crossing', 5, 4, 10),
    ('square_w10_h10', 'square_crossing', 10, 4, 10),
    ('circle_r4_h10', 'circle_crossing', 10, 4, 10),
    ('square_w10_h20', 'square_crossing', 20, 4, 10),
    ('circle_r6_h12', 'circle_crossing', 12, 6, 10),
    ('square_w14_h20', 'square_crossing', 20, 4, 14),
)
OUTCOMES = ('ReachGoal', 'Collision', 'Timeout')


def run_scenes(config, make_episode, on_scene=None):
    """Call make_episode(scene) once, then its returned function for each case.

    The episode function returns scene, case_id, outcome, time and path_length.
    Adapters own environment setup, policy, case generation and case persistence.
    """
    evaluation = config['evaluation']
    scenes = evaluation['scenes']
    observed = [tuple(scene[k] for k in ('name', 'rule', 'humans', 'circle_radius', 'square_width')) for scene in scenes]
    if observed != list(SCENES) or evaluation['robot_visible'] is not False or evaluation['case_start'] != 0:
        raise ValueError('Evaluation does not match frozen scenes, visibility or case start')
    count = evaluation['episodes']
    if (config['kind'], count) not in (('formal', 500), ('smoke', 2)):
        raise ValueError('Invalid episode count for evaluation kind')
    rows = []
    for scene in scenes:
        episode = make_episode(scene)
        counts = dict.fromkeys(OUTCOMES, 0)
        successes = []
        seen = set()
        started = time.monotonic()
        for case in range(count):
            summary = episode(case)
            if not isinstance(summary, dict) or summary.get('scene') != scene['name'] or type(summary.get('case_id')) is not int:
                raise ValueError('Missing or invalid case identity')
            case_id = summary['case_id']
            if case_id in seen or case_id != case:
                raise ValueError('Duplicate, missing or unexpected case')
            seen.add(case_id)
            outcome = summary.get('outcome')
            if outcome not in counts:
                raise ValueError('Unknown terminal outcome')
            counts[outcome] += 1
            if outcome == 'ReachGoal':
                values = (summary.get('time'), summary.get('path_length'))
                if any(type(value) not in (int, float) or not math.isfinite(value) or value < 0 for value in values):
                    raise ValueError('Invalid success time or path length')
                successes.append(values)
        row = dict(scene=scene['name'], counts=counts, elapsed_seconds=time.monotonic() - started,
                   n=count, SR=counts['ReachGoal']/count, CR=counts['Collision']/count, TR=counts['Timeout']/count,
                   success_time_mean_s=sum(v[0] for v in successes)/len(successes) if successes else None,
                   success_path_mean_m=sum(v[1] for v in successes)/len(successes) if successes else None)
        rows.append(row)
        if on_scene is not None:
            on_scene(rows)
    return rows

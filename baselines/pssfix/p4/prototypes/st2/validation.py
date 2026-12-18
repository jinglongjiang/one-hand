"""Greedy ST² validation with reproducible cases and durable episode records."""
import gzip
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import time
from unittest.mock import patch

import numpy as np
import torch
from crowd_sim.envs.utils.state import JointState


_FIELDS = ('px', 'py', 'vx', 'vy', 'radius', 'gx', 'gy', 'v_pref', 'theta')
_DEFAULT_CASES = range(500)


def _snapshot(env):
    def agent(a):
        return {key: float(getattr(a, key)) for key in _FIELDS}
    return {'robot': agent(env.robot), 'humans': [agent(h) for h in env.humans]}


def _encoded(value):
    return json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()


def audited_reset(reset_function, env, phase, case):
    """Reset an explicit train/val case and capture its actual seed and initial state."""
    if phase not in ('train', 'val') or type(case) is not int or not 0 <= case < env.case_size[phase]:
        raise ValueError('reset requires an explicit in-range train or val case')
    calls = []
    original_seed = np.random.seed

    def record_seed(seed):
        calls.append(int(seed))
        original_seed(seed)

    with patch.object(np.random, 'seed', side_effect=record_seed):
        observation = reset_function(phase, case)
    expected = case if phase == 'val' else env.case_capacity['val'] + env.case_capacity['test'] + case
    if calls != [expected]:
        raise RuntimeError(f'unexpected reset seeds for {phase} case {case}: {calls}')
    initial = _snapshot(env)
    return observation, {'seed': calls[0], 'initial_state': initial,
                         'initial_sha256': hashlib.sha256(_encoded(initial)).hexdigest()}


def _progress(path, value):
    temp = path.with_suffix('.tmp')
    with temp.open('w') as f:
        json.dump(value, f, sort_keys=True, allow_nan=False)
        f.write('\n')
        f.flush()
        os.fsync(f.fileno())
    os.replace(temp, path)


def validate(env, policy, output, *, case_ids=_DEFAULT_CASES, phase='val'):
    """Evaluate explicit validation cases; train phase is reserved for smoke.

    Val requires exactly IDs 0..499. Train smoke requires explicit unique IDs.
    A new output directory receives episodes.jsonl, progress.json and compressed
    collision/timeout trajectories. No test reset or environment lookahead occurs.
    """
    if phase == 'train' and case_ids is _DEFAULT_CASES:
        raise ValueError('train smoke case IDs must be explicitly specified')
    cases = list(case_ids)
    if phase not in ('val', 'train'):
        raise ValueError('only val and train smoke are permitted')
    if (not cases or any(type(case) is not int for case in cases)
            or len(set(cases)) != len(cases)):
        raise ValueError('case IDs must be unique integers')
    if phase == 'val' and cases != list(range(500)):
        raise ValueError('validation requires exactly case IDs 0..499 in order')
    if phase == 'train' and any(case < 0 for case in cases):
        raise ValueError('train smoke case IDs must be nonnegative')
    if any(case >= env.case_size[phase] for case in cases):
        raise ValueError('case ID exceeds configured split size')
    if env.robot.policy is not policy or policy.model is None:
        raise ValueError('robot must use the supplied policy with a bound model')
    if env.robot.visible:
        raise ValueError('validation requires an invisible robot')
    if policy.query_env:
        raise ValueError('environment lookahead must be disabled')
    if policy.phase not in ('val', 'test') or policy.model.training:
        raise ValueError('policy and model must be in evaluation mode')
    if (policy.device.type != 'cpu' or any(p.device.type != 'cpu' for p in policy.model.parameters())
            or any(b.device.type != 'cpu' for b in policy.model.buffers())):
        raise ValueError('validation requires a CPU policy and model')

    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    progress_path = output / 'progress.json'
    progress = {'status': 'RUNNING', 'phase': phase, 'requested': len(cases), 'completed': 0}
    _progress(progress_path, progress)
    hashes, records, all_decisions = set(), [], []
    try:
        with (output / 'episodes.jsonl').open('x') as episodes, torch.no_grad():
            for case in cases:
                observation, audit = audited_reset(env.reset, env, phase, case)
                digest = audit['initial_sha256']
                if digest in hashes:
                    raise RuntimeError(f'duplicate initial state for {phase} case {case}')
                hashes.add(digest)
                policy.reset()
                trajectory, decisions = [], []
                distance = 0.0
                while True:
                    joint = JointState(env.robot.get_full_state(), observation)
                    before = _snapshot(env)
                    start = time.perf_counter()
                    action = policy.predict(joint)
                    decisions.append((time.perf_counter() - start) * 1000)
                    observation, reward, done, info = env.step(action)
                    after = _snapshot(env)
                    distance += math.hypot(after['robot']['px'] - before['robot']['px'],
                                           after['robot']['py'] - before['robot']['py'])
                    trajectory.append({'state': before, 'action': [float(action.vx), float(action.vy)],
                                       'reward': float(reward)})
                    if done:
                        break
                outcome = type(info).__name__
                if outcome not in ('ReachGoal', 'Collision', 'Timeout'):
                    raise RuntimeError(f'unexpected terminal outcome: {outcome}')
                if outcome != 'ReachGoal':
                    trace = {'phase': phase, 'case_id': case, 'seed': audit['seed'], 'initial_sha256': digest,
                             'steps': trajectory, 'terminal_state': after, 'outcome': outcome}
                    with gzip.open(output / f'{phase}-{case}-failure.json.gz', 'wb') as f:
                        f.write(_encoded(trace))
                row = {'phase': phase, 'case_id': case, **audit, 'outcome': outcome, 'steps': len(trajectory),
                       'duration_s': float(env.global_time), 'path_length': distance,
                       'decision_p50_ms': statistics.median(decisions),
                       'decision_total_ms': sum(decisions)}
                episodes.write(_encoded(row).decode() + '\n')
                episodes.flush()
                os.fsync(episodes.fileno())
                records.append(row)
                all_decisions.extend(decisions)
                progress.update(completed=len(records), last_case_id=case)
                _progress(progress_path, progress)
        counts = {name: sum(row['outcome'] == name for row in records)
                  for name in ('ReachGoal', 'Collision', 'Timeout')}
        successes = [row for row in records if row['outcome'] == 'ReachGoal']
        result = {'phase': phase, 'episodes': len(records), 'counts': counts,
                  'rates': {name: count / len(records) for name, count in counts.items()},
                  'mean_duration_s': statistics.mean(row['duration_s'] for row in records),
                  'mean_path_length': statistics.mean(row['path_length'] for row in records),
                  'success_mean_duration_s': statistics.mean(row['duration_s'] for row in successes) if successes else None,
                  'success_mean_path_length': statistics.mean(row['path_length'] for row in successes) if successes else None,
                  'decision_p50_ms': statistics.median(all_decisions),
                  'decision_mean_ms': statistics.mean(all_decisions)}
        progress.update(status='COMPLETED', result=result)
        _progress(progress_path, progress)
        return result
    except BaseException as exc:
        progress.update(status='FAILED', error=f'{type(exc).__name__}: {exc}')
        _progress(progress_path, progress)
        raise

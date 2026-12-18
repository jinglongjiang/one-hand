import gzip
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import torch
from crowd_sim.envs.utils.action import ActionXY
from crowd_sim.envs.utils.state import FullState
from p4.prototypes.st2.validation import _encoded, audited_reset, validate


class Agent:
    def __init__(self, x=0):
        self.px, self.py, self.vx, self.vy = x, 0., 0., 0.
        self.radius, self.gx, self.gy, self.v_pref, self.theta = .3, 4., 0., 1., 0.
        self.visible = False
        self.policy = None

    def get_full_state(self):
        return FullState(*(getattr(self, k) for k in
                           ('px', 'py', 'vx', 'vy', 'radius', 'gx', 'gy', 'v_pref', 'theta')))


class Policy:
    def __init__(self):
        self.model = torch.nn.Linear(1, 1).eval()
        self.phase = 'val'
        self.device = torch.device('cpu')
        self.query_env = False

    def reset(self):
        pass

    def predict(self, joint):
        return ActionXY(1., 0.)


class FakeEnv:
    case_size = {'train': 100000, 'val': 500, 'test': 500}
    case_capacity = {'train': 100000, 'val': 1000, 'test': 1000}

    def __init__(self, policy, duplicate=False, bad_seed=False):
        self.robot = Agent()
        self.robot.policy = policy
        self.duplicate, self.bad_seed = duplicate, bad_seed
        self.resets = []

    def reset(self, phase, case):
        self.resets.append((phase, case))
        np.random.seed(case + (2000 if phase == 'train' else 0) + int(self.bad_seed))
        self.robot.px = 0.
        self.humans = [Agent(1 if self.duplicate else case)]
        self.global_time = 0.
        return []

    def step(self, action):
        self.robot.px += .25
        self.global_time += .25
        return [], -.25, True, type('Collision', (), {})()


class ValidationTests(unittest.TestCase):
    def test_audited_reset_and_success_only_metrics(self):
        policy = Policy()
        env = FakeEnv(policy)
        _, audit = audited_reset(env.reset, env, 'train', 735)
        self.assertEqual(audit['seed'], 2735)
        self.assertEqual(audit['initial_sha256'], hashlib.sha256(_encoded(audit['initial_state'])).hexdigest())
        def success_step(action):
            env.robot.px += .5
            env.global_time += .5
            return [], 1., True, type('ReachGoal', (), {})()
        env.step = success_step
        with tempfile.TemporaryDirectory() as tmp:
            result = validate(env, policy, Path(tmp) / 'out', phase='train', case_ids=[735])
            self.assertEqual(result['success_mean_duration_s'], .5)
            self.assertEqual(result['success_mean_path_length'], .5)

    def test_full_validation_uses_all_val_ids_as_seeds(self):
        policy = Policy()
        env = FakeEnv(policy)
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / 'validation'
            result = validate(env, policy, output)
            rows = [json.loads(line) for line in (output / 'episodes.jsonl').read_text().splitlines()]
            self.assertEqual(result['episodes'], 500)
            self.assertEqual([r['seed'] for r in rows], list(range(500)))
            self.assertEqual(env.resets, [('val', i) for i in range(500)])
            self.assertEqual(len({r['initial_sha256'] for r in rows}), 500)

    def test_train_smoke_records_actual_seed_and_failure_trace(self):
        policy = Policy()
        env = FakeEnv(policy)
        with tempfile.TemporaryDirectory() as tmp:
            output = Path(tmp) / 'validation'
            result = validate(env, policy, output, phase='train', case_ids=[735, 736])
            self.assertEqual(env.resets, [('train', 735), ('train', 736)])
            self.assertEqual(result['counts'], {'ReachGoal': 0, 'Collision': 2, 'Timeout': 0})
            self.assertIsNone(result['success_mean_duration_s'])
            self.assertIsNone(result['success_mean_path_length'])
            rows = [json.loads(line) for line in (output / 'episodes.jsonl').read_text().splitlines()]
            self.assertEqual([r['seed'] for r in rows], [2735, 2736])
            for row in rows:
                self.assertEqual(row['initial_sha256'], hashlib.sha256(_encoded(row['initial_state'])).hexdigest())
                self.assertEqual(row['path_length'], .25)
                with gzip.open(output / f"train-{row['case_id']}-failure.json.gz", 'rt') as f:
                    trace = json.load(f)
                self.assertEqual(trace['initial_sha256'], row['initial_sha256'])
                self.assertEqual(trace['steps'][0]['action'], [1., 0.])
            self.assertEqual(json.loads((output / 'progress.json').read_text())['status'], 'COMPLETED')

    def test_rejects_wrong_splits_duplicate_initial_states_and_bad_seed(self):
        policy = Policy()
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            with self.assertRaises(ValueError):
                validate(FakeEnv(policy), policy, root / 'test', phase='test', case_ids=[0])
            with self.assertRaises(ValueError):
                validate(FakeEnv(policy), policy, root / 'val', case_ids=[0])
            visible_env = FakeEnv(policy)
            visible_env.robot.visible = True
            with self.assertRaises(ValueError):
                validate(visible_env, policy, root / 'visible', phase='train', case_ids=[735])
            with self.assertRaises(RuntimeError):
                validate(FakeEnv(policy, duplicate=True), policy, root / 'dup', phase='train', case_ids=[735, 736])
            self.assertEqual(json.loads((root / 'dup/progress.json').read_text())['completed'], 1)
            with self.assertRaises(RuntimeError):
                validate(FakeEnv(policy, bad_seed=True), policy, root / 'seed', phase='train', case_ids=[735])
            self.assertEqual(json.loads((root / 'seed/progress.json').read_text())['status'], 'FAILED')


if __name__ == '__main__':
    unittest.main()

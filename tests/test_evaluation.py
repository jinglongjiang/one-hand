import copy
import csv
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from p4.evaluation import SCENES, run_scenes


def fixture():
    names = ('name', 'rule', 'humans', 'circle_radius', 'square_width')
    return {'kind': 'smoke', 'evaluation': {'episodes': 2, 'case_start': 0, 'robot_visible': False,
            'scenes': [dict(zip(names, scene)) for scene in SCENES]}}


class EvaluationTests(unittest.TestCase):
    def test_six_scene_adapter_and_metrics(self):
        config = fixture()
        calls, snapshots = [], []
        def adapter(scene):
            def episode(case):
                calls.append((scene['name'], case))
                outcome = ('ReachGoal', 'Collision', 'Timeout')[(len(calls) - 1) % 3]
                return dict(scene=scene['name'], case_id=case, outcome=outcome, time=4, path_length=3)
            return episode
        rows = run_scenes(config, adapter, lambda current: snapshots.append(copy.deepcopy(current)))
        self.assertEqual(calls, [(scene[0], case) for scene in SCENES for case in range(2)])
        self.assertEqual(len(snapshots), 6)
        self.assertEqual(sum(row['counts']['ReachGoal'] for row in rows), 4)
        self.assertEqual(sum(row['counts']['Collision'] for row in rows), 4)
        self.assertEqual(sum(row['counts']['Timeout'] for row in rows), 4)
        self.assertEqual((rows[0]['n'], rows[0]['SR'], rows[0]['CR'], rows[0]['TR']), (2, .5, .5, 0))
        self.assertEqual((rows[0]['success_time_mean_s'], rows[0]['success_path_mean_m']), (4, 3))
        self.assertIsNone(rows[2]['success_time_mean_s'])

    def test_missing_duplicate_wrong_scene_and_outcome_fail(self):
        for error in ('missing', 'duplicate', 'scene', 'outcome'):
            with self.subTest(error=error):
                def adapter(scene):
                    def episode(case):
                        if error == 'missing' and case == 1:
                            return None
                        return dict(scene='wrong' if error == 'scene' else scene['name'],
                                    case_id=0 if error == 'duplicate' else case,
                                    outcome='wrong' if error == 'outcome' else 'Timeout')
                    return episode
                with self.assertRaises(ValueError):
                    run_scenes(fixture(), adapter)

    def test_cli_writes_table_and_failure_never_completes(self):
        with tempfile.TemporaryDirectory() as temporary:
            base = Path(temporary)
            for factory in ('scene_factory', 'broken_factory'):
                output = base / factory
                result = subprocess.run([sys.executable, '-m', 'p4.evaluation', '--config',
                    'configs/smoke.yaml', '--adapter', 'tests.evaluation_fixture:' + factory,
                    '--output-dir', str(output)], capture_output=True, text=True)
                if factory == 'scene_factory':
                    self.assertEqual(result.returncode, 0, result.stderr)
                    self.assertEqual(len((output / 'cases.jsonl').read_text().splitlines()), 12)
                    self.assertEqual(len(json.loads((output / 'metrics.json').read_text())), 6)
                    with (output / 'metrics.csv').open() as stream:
                        table = list(csv.DictReader(stream))
                    self.assertEqual(len(table), 6)
                    self.assertEqual(table[0]['success_time_mean_s'], '4.0')
                    self.assertEqual(table[0]['success_path_mean_m'], '3.0')
                    self.assertEqual(json.loads((output / 'completion.json').read_text())['status'], 'COMPLETED')
                else:
                    self.assertNotEqual(result.returncode, 0)
                    self.assertFalse((output / 'completion.json').exists())
                    self.assertFalse((output / 'metrics.csv').exists())
                    self.assertFalse((output / 'metrics.json').exists())

    def test_reject_changed_contract(self):
        for key, value in [('robot_visible', True), ('case_start', 1), ('episodes', 500)]:
            config = fixture()
            config['evaluation'][key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                run_scenes(config, lambda scene: None)
        config = fixture()
        config['evaluation']['scenes'][0]['humans'] = 6
        with self.assertRaises(ValueError):
            run_scenes(config, lambda scene: None)


if __name__ == '__main__':
    unittest.main()

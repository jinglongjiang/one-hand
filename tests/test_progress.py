import json
from pathlib import Path
import tempfile
import unittest
from p4.progress import count, metric_rows, write_curve


LOG = '''2026-12-12, INFO: TRAIN has success rate: 0.90, collision rate: 0.01, nav time: 10.00, total reward: 0.1240
2026-12-12, INFO: Finish imitation learning. Weights saved.
2026-12-12, INFO: VAL   in episode 0 has success rate: 0.80, collision rate: 0.02, nav time: 12.40, total reward: 0.1000
2026-12-12, INFO: TRAIN in episode 6 has success rate: 0.00, collision rate: 1.00, nav time: 25.00, total reward: -0.0200
'''


class ProgressTests(unittest.TestCase):
    def test_partial_training_and_curve_are_distinct(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            (root / 's42/model').mkdir(parents=True)
            log = root / 's42/model/output.log'
            log.write_text(LOG)
            (root / 's42/manifest.json').write_text(json.dumps({'mode': 'train', 'config': {'training': {'il_episodes': 3000}}}))
            self.assertEqual(count(root), 3007)
            rows = write_curve(log, root / 'curve.csv')
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]['phase'], 'VAL')
            self.assertEqual(rows[0]['success_rate'], 0.8)
            self.assertIsNone(metric_rows(LOG)[0]['episode'])
            self.assertEqual(metric_rows(LOG)[2]['reward'], -0.02)
            (root / 's42-eval').mkdir()
            (root / 's42-eval/manifest.json').write_text(json.dumps({'mode': 'eval'}))
            (root / 's42-eval/cases.jsonl').write_text('{"case_id":0}\n{"case_id":1}\n')
            self.assertEqual(count(root), 3009)
            with (root / 's42-eval/cases.jsonl').open('a') as stream:
                stream.write('{"case_id":2}\n')
            self.assertEqual(count(root), 3010)


if __name__ == '__main__':
    unittest.main()

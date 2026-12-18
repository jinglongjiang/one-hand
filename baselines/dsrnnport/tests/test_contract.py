import configparser
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from p4.run import ROOT, load_config, prepare_ini, verify_source


class Contract(unittest.TestCase):
    def test_dirty_tree_fails_before_source_or_training(self):
        with patch('p4.run.subprocess.check_output', return_value=' M p4/run.py\n'):
            with self.assertRaisesRegex(RuntimeError, 'dirty worktree'):
                verify_source()

    def test_frozen_formal(self):
        c = load_config(ROOT / 'configs/sarl.yaml')
        self.assertEqual(c['seeds'], [42, 47, 48])
        self.assertEqual(c['training']['train_episodes'], 10000)
        self.assertEqual(c['evaluation']['episodes'], 500)

    def test_upstream_hashes(self):
        rows = json.loads((ROOT / 'third_party/manifest.json').read_text())
        for row in rows:
            self.assertEqual(hashlib.sha256((ROOT / row['path']).read_bytes()).hexdigest(), row['sha256'])

    def test_generated_ini_preserves_native_semantics(self):
        c = load_config(ROOT / 'configs/sarl.yaml')
        with tempfile.TemporaryDirectory() as directory:
            prepare_ini(c, Path(directory) / 'configs')
            p = configparser.RawConfigParser()
            p.read(str(Path(directory) / 'configs/env.config'))
            self.assertEqual(p.getfloat('reward', 'collision_penalty'), -0.25)
            self.assertEqual(p.getfloat('reward', 'discomfort_penalty_factor'), 0.5)
            self.assertFalse(p.getboolean('robot', 'visible'))
            p.read(str(Path(directory) / 'configs/policy.config'))
            self.assertTrue(p.getboolean('action_space', 'query_env'))

    def test_training_cannot_use_dense_scene(self):
        import yaml
        c = load_config(ROOT / 'configs/sarl.yaml')
        c['training']['human_num'] = 20
        with tempfile.NamedTemporaryFile(mode='w', suffix='.yaml') as file:
            yaml.safe_dump(c, file)
            file.flush()
            with self.assertRaises(AssertionError):
                load_config(file.name)


if __name__ == '__main__':
    unittest.main()

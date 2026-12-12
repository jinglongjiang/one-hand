import os
from pathlib import Path
import tempfile
import unittest
import subprocess
import sys

from p4.run import ROOT


class ScopeTests(unittest.TestCase):
    def test_training_thread_setup_in_fresh_process(self):
        code = ('from p4.run import seed_all; import torch; '
                'seed_all(42,1,"cpu"); '
                'assert torch.get_num_threads()==1; assert torch.get_num_interop_threads()==1')
        subprocess.run([sys.executable, '-c', code], check=True)

    def test_runtime_temp_and_caches_stay_in_new_repository(self):
        scope = (ROOT / '.artifacts').resolve()
        for name in ('TMPDIR', 'MPLCONFIGDIR', 'XDG_CACHE_HOME', 'TORCH_HOME'):
            path = Path(os.environ[name]).resolve()
            self.assertIn(scope, path.parents)
        with tempfile.TemporaryDirectory() as temporary:
            self.assertIn(scope, Path(temporary).resolve().parents)


if __name__ == '__main__':
    unittest.main()

import os
from pathlib import Path
import tempfile
import unittest

from p4.run import ROOT


class ScopeTests(unittest.TestCase):
    def test_runtime_temp_and_caches_stay_in_new_repository(self):
        scope = (ROOT / '.artifacts').resolve()
        for name in ('TMPDIR', 'MPLCONFIGDIR', 'XDG_CACHE_HOME', 'TORCH_HOME'):
            path = Path(os.environ[name]).resolve()
            self.assertIn(scope, path.parents)
        with tempfile.TemporaryDirectory() as temporary:
            self.assertIn(scope, Path(temporary).resolve().parents)


if __name__ == '__main__':
    unittest.main()

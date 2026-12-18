import json
import os
from pathlib import Path
import runpy
import subprocess
import sys
import tempfile
import unittest


RELAY = Path(__file__).resolve().parents[1] / "scripts/p4t-event-relay.py"
MODULE = runpy.run_path(str(RELAY))
THREAD = "00000000-0000-4000-8000-000000000123"
WAITER = [99999999, 123]


class EventRelayTests(unittest.TestCase):
    def write_waiter(self, root):
        lane = root / "lanes/L0"
        lane.mkdir(parents=True, exist_ok=True)
        (lane / "4090-wait-pid").write_text(str(WAITER[0]))
        (lane / "4090-wait-start-ticks").write_text(str(WAITER[1]))
        return lane

    def test_stale_and_wrong_identity_are_excluded(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            lane = self.write_waiter(root)
            exit_file = lane / "4090-wait-exit"
            sentinel = lane / "4090-wait-sentinel"
            exit_file.write_text("1")
            sentinel.write_text("done")
            self.assertTrue(MODULE["env_waiter_finished"](root, WAITER))
            os.utime(exit_file, (1, 1))
            self.assertFalse(MODULE["env_waiter_finished"](root, WAITER))
            with self.assertRaisesRegex(ValueError, "identity"):
                MODULE["env_waiter_finished"](root, [WAITER[0], 999])

    def test_waits_for_all_five_nonempty_files(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            paths = MODULE["MILESTONES"]["five_literature_files"][1]
            for relative in paths:
                path = root / relative
                path.parent.mkdir(parents=True)
                path.write_text("paper and source" if relative != paths[-1] else " \n")
            self.assertIsNone(MODULE["ready_evidence"](root, paths))
            (root / paths[-1]).write_text("paper and source")
            self.assertEqual(set(MODULE["ready_evidence"](root, paths)), set(paths))

    def test_real_entry_with_fake_queue_records_attempts_once(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            self.write_waiter(root)
            for _, paths in MODULE["MILESTONES"].values():
                for relative in paths:
                    path = root / relative
                    path.parent.mkdir(parents=True, exist_ok=True)
                    path.write_text("1" if relative.endswith("wait-exit") else "fixture")
            capture = root / "queue-calls"
            fake = root / "codex"
            fake.write_text(
                f"#!{sys.executable}\n"
                "import json, os, sys\n"
                "with open(os.environ['QUEUE_CAPTURE'], 'a') as stream:\n"
                "    stream.write(json.dumps(sys.argv[1:]) + '\\n')\n"
                "if 'directions' in sys.argv[-1]: print('Warning: resume failed', file=sys.stderr)\n"
                "sys.exit(7 if 'short_matrix_exit' in sys.argv[-1] else 0)\n"
            )
            fake.chmod(0o700)
            env = dict(os.environ, PATH=str(root), QUEUE_CAPTURE=str(capture))
            command = [sys.executable, str(RELAY), str(root), "--thread", THREAD,
                       "--env-waiter", *map(str, WAITER)]
            for _ in range(2):
                result = subprocess.run(command, env=env, timeout=5)
                self.assertEqual(result.returncode, 1)
            calls = [json.loads(line) for line in capture.read_text().splitlines()]
            self.assertEqual(len(calls), 4)
            for args in calls:
                self.assertEqual(args[:-1], ["queue", "--thread", THREAD, "--resume", "--message"])
                self.assertNotIn("fixture", args[-1])
            ledger = json.loads((root / "yi-event-relay.json").read_text())
            self.assertEqual(ledger["status"], "needs_review")
            self.assertGreater(ledger["start_ticks"], 0)
            self.assertEqual(ledger["events"]["directions"]["delivery"], "queued")
            self.assertEqual(ledger["events"]["directions"]["resume"], "warning_unconfirmed")
            self.assertEqual(ledger["events"]["env_waiter_exit"]["resume"], "unconfirmed")
            self.assertEqual(ledger["events"]["short_matrix_exit"]["returncode"], 7)
            self.assertEqual(ledger["events"]["short_matrix_exit"]["delivery"], "needs_review")

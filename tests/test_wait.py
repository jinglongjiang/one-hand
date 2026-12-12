import json
import os
from pathlib import Path
import subprocess
import tempfile
import unittest
from unittest.mock import patch

from p4.wait import process_identity, trigger_once, verify_completion, wait_controller


COUNTS = {"completed_train_runs": 3, "completed_eval_runs": 3, "completed_scenes": 18,
          "total_seeds": 3, "total_scenes": 18}


class WaitTests(unittest.TestCase):
    def test_entrypoint_works_through_external_symlink(self):
        repo = Path(__file__).resolve().parents[1]
        artifacts = repo / ".artifacts"
        artifacts.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=str(artifacts)) as temporary:
            link = Path(temporary) / "p4-test-wait.sh"
            link.symlink_to(repo / "scripts/wait.sh")
            result = subprocess.run([str(link), "--help"], capture_output=True, text=True, timeout=5)
            self.assertEqual(result.returncode, 0, result.stderr)
            self.assertIn("handoff_prompt", result.stdout)

    def test_identity_short_real_process(self):
        child = subprocess.Popen(["python3", "-c", "import sys; sys.stdin.read()"], stdin=subprocess.PIPE)
        identity = process_identity(child.pid)
        self.assertIsInstance(identity[0], int)
        child.communicate(b"", timeout=5)
        self.assertIsNone(process_identity(child.pid))

    def test_exit_without_sentinel_is_failure(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            self.assertEqual(verify_completion(directory, 0)["state"], "FAILED")
            completion = directory / "completion.json"
            completion.write_text(json.dumps({"state": "COMPLETED", "exit_code": 1}))
            self.assertEqual(verify_completion(directory, 0)["state"], "FAILED")
            completion.write_text(json.dumps({"state": "COMPLETED", "exit_code": 0}))
            self.assertEqual(verify_completion(directory, 0)["state"], "FAILED")
            completion.write_text(json.dumps({"state": "COMPLETED", "exit_code": 0, "metrics": COUNTS}))
            self.assertEqual(verify_completion(directory, 0)["state"], "COMPLETED")
            self.assertEqual(verify_completion(directory, completion.stat().st_mtime_ns + 1)["state"], "FAILED")

    def test_reused_pid_does_not_wait_or_kill(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            identity = {"pid": os.getpid(), "start_ticks": process_identity(os.getpid())[0] + 1}
            (directory / "controller.json").write_text(json.dumps(identity))
            (directory / "completion.json").write_text(json.dumps({"state": "COMPLETED", "exit_code": 0, "metrics": COUNTS}))
            with patch("p4.wait.resource_snapshot", return_value={}), patch("p4.wait.time.sleep") as sleep:
                result = wait_controller(directory)
                sleep.assert_not_called()
            self.assertEqual(result["process_end"], "pid_reused")
            self.assertEqual(result["metrics"], COUNTS)
            self.assertTrue((directory / "wait-summary.json").exists())

    def test_single_fresh_trigger_and_no_real_codex_call(self):
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            prompt = directory / "prompt.txt"
            prompt.write_text("Read handoff; do not restart failed jobs.")
            with patch("p4.wait.subprocess.run", return_value=subprocess.CompletedProcess([], 7)) as call:
                self.assertEqual(trigger_once(directory, prompt, directory), 7)
                command = call.call_args[0][0]
                self.assertIn("gpt-6.1-terra", command)
                self.assertIn('model_reasoning_effort="high"', command)
                self.assertIn('approval_policy="never"', command)
                self.assertIn("danger-full-access", command)
                self.assertNotIn("--dangerously-bypass-approvals-and-sandbox", command)
                self.assertNotIn("resume", command)
                with self.assertRaises(FileExistsError):
                    trigger_once(directory, prompt, directory)
                self.assertEqual(call.call_count, 1)


if __name__ == "__main__":
    unittest.main()

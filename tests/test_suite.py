import json
from pathlib import Path
import tempfile
import threading
import unittest
import sys
from unittest.mock import patch

from p4.suite import SCENES, Suite, execute_phase, load_plan, phase_command, phase_path, validate_completion


HASH = "a" * 40
CHECKPOINT = "b" * 64


def plan():
    return {"config": "configs/sarl.yaml", "assignments": [
        {"seed": seed, "lane": "school0", "machine": "school", "device": "cpu",
         "repo": "/home/poult/Jasper的文档/paper4/code",
         "env": "/home/poult/Jasper的文档/paper4/jasper_p4",
         "run_root": "/home/poult/Jasper的文档/paper4/paper4-q1-runs/fake-test"}
        for seed in (42, 47, 48)]}


def completion(assignment, mode):
    result = {"checkpoint": str(phase_path(assignment, "train") / "model/rl_model.pth"),
              "checkpoint_sha256": CHECKPOINT}
    if mode == "train":
        result.update(rl_episodes=10000, il_episodes=3000)
    else:
        result.update(training_git_hash=HASH, scenes=[
            {"scene": name, "counts": {"ReachGoal": 450, "Collision": 25, "Timeout": 25}, "elapsed_seconds": 1.0}
            for name in SCENES])
    return {"status": "COMPLETED", "exit_code": 0, "seed": assignment["seed"],
            "mode": mode, "git_hash": HASH, "machine": assignment["machine"],
            "pid": 123, "start_ticks": 456, "start_time": "test-start", "end_time": "test-end", "result": result}


class SuiteTests(unittest.TestCase):
    def test_real_short_subprocess_preserves_transport_log_and_evidence(self):
        a = plan()["assignments"][0]
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary)
            evidence = {"completion.json": completion(a, "train")}
            with patch("p4.suite.phase_command", return_value=[sys.executable, "-c", "print('fake worker completed')"]), patch("p4.suite.read_evidence", return_value=evidence):
                code, result = execute_phase(a, "train", HASH, output)
            self.assertEqual(code, 0)
            self.assertEqual(result, evidence)
            self.assertIn("fake worker completed", (output / "s42-train-transport.log").read_text())
            self.assertEqual(json.loads((output / "s42-train-evidence.json").read_text()), evidence)

    def test_static_success_counts_and_duplicate_directory_refused(self):
        calls = []
        def fake(a, mode, git_hash, output):
            calls.append((a["seed"], mode))
            return 0, {"completion.json": completion(a, mode)}
        with tempfile.TemporaryDirectory() as temporary, patch("p4.suite.execute_phase", side_effect=fake):
            output = Path(temporary) / "suite"
            suite = Suite(plan(), output, HASH)
            self.assertEqual(suite.run(), 0)
            result = json.loads((output / "completion.json").read_text())
            self.assertEqual(result["state"], "COMPLETED")
            self.assertEqual(result["metrics"]["completed_train_runs"], 3)
            self.assertEqual(result["metrics"]["completed_eval_runs"], 3)
            self.assertEqual(result["metrics"]["completed_scenes"], 18)
            self.assertEqual(calls, [(42, "train"), (42, "eval"), (47, "train"), (47, "eval"), (48, "train"), (48, "eval")])
            with self.assertRaises(FileExistsError):
                Suite(plan(), output, HASH)

    def test_transport_failure_stops_later_phases_without_retry(self):
        calls = []
        def fake(a, mode, git_hash, output):
            calls.append((a["seed"], mode))
            return 255, {"manifest.json": {"status": "RUNNING", "pid": 123}, "completion.json": None}
        with tempfile.TemporaryDirectory() as temporary, patch("p4.suite.execute_phase", side_effect=fake):
            output = Path(temporary) / "suite"
            suite = Suite(plan(), output, HASH)
            self.assertEqual(suite.run(), 1)
            result = json.loads((output / "completion.json").read_text())
            self.assertEqual(result["metrics"]["completed_train_runs"], 0)
            self.assertEqual(calls, [(42, "train")])
            self.assertEqual(len(result["metrics"]["failures"]), 1)

    def test_other_active_worker_finishes_but_does_not_start_eval(self):
        configuration = plan()
        configuration["assignments"][1]["lane"] = "school1"
        both_started = threading.Barrier(2)
        failure_recorded = threading.Event()
        calls = []
        suite = None
        def fake(a, mode, git_hash, output):
            calls.append((a["seed"], mode))
            both_started.wait(timeout=5)
            if a["seed"] == 42:
                return 1, {"completion.json": None}
            self.assertTrue(suite.failed.wait(timeout=5))
            failure_recorded.set()
            return 0, {"completion.json": completion(a, mode)}
        with tempfile.TemporaryDirectory() as temporary, patch("p4.suite.execute_phase", side_effect=fake):
            suite = Suite(configuration, Path(temporary) / "suite", HASH)
            self.assertEqual(suite.run(), 1)
            self.assertTrue(failure_recorded.is_set())
            self.assertEqual(set(calls), {(42, "train"), (47, "train")})
            self.assertEqual(suite.status["completed_train_runs"], 1)
            self.assertEqual(suite.status["completed_eval_runs"], 0)

    def test_completion_requires_each_scene_and_checkpoint_lineage(self):
        a = plan()["assignments"][0]
        result = completion(a, "eval")
        self.assertEqual(len(validate_completion(result, a, "eval", HASH, CHECKPOINT)["scenes"]), 6)
        result["result"]["scenes"][0]["counts"]["ReachGoal"] = 449
        with self.assertRaises(ValueError):
            validate_completion(result, a, "eval", HASH, CHECKPOINT)
        result = completion(a, "eval")
        result["result"]["scenes"][0]["scene"] = "wrong-scene"
        with self.assertRaises(ValueError):
            validate_completion(result, a, "eval", HASH, CHECKPOINT)
        with self.assertRaises(ValueError):
            validate_completion(completion(a, "eval"), a, "eval", HASH, "c" * 64)
        with self.assertRaises(ValueError):
            validate_completion(completion(a, "train"), a, "train", "wrong-commit")

    def test_static_plan_boundaries_and_script_entry(self):
        with tempfile.TemporaryDirectory() as temporary:
            path = Path(temporary) / "plan.json"
            data = plan()
            path.write_text(json.dumps(data))
            self.assertEqual(load_plan(path), data)
            command = phase_command(data["assignments"][0], "train", HASH)
            self.assertIn("scripts/train.sh", command[-1])
            self.assertIn("nice -n 19", command[-1])
            self.assertNotIn("python -m p4.run", command[-1])
            data["assignments"][0]["run_root"] = "/tmp/not-authorized"
            path.write_text(json.dumps(data))
            with self.assertRaises(ValueError):
                load_plan(path)


if __name__ == "__main__":
    unittest.main()

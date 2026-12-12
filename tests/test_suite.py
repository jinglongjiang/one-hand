import json
from pathlib import Path
import tempfile
import threading
import unittest
import sys
import shlex
import subprocess
import copy
from unittest.mock import patch

from p4.suite import ROOT, SCENES, Suite, execute_phase, load_plan, phase_command, phase_path, validate_completion
from p4.wait import verify_completion, verify_suite_counts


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
        result.update(rl_episodes=assignment.get("expected_config", {}).get("training", {}).get("train_episodes", 10000), il_episodes=3000)
    else:
        result.update(training_git_hash=HASH, scenes=[
            {"scene": name, "counts": {"ReachGoal": 450, "Collision": 25, "Timeout": 25}, "elapsed_seconds": 1.0}
            for name in SCENES])
    manifest = {"status": "COMPLETED", "exit_code": 0, "seed": assignment["seed"],
            "mode": mode, "git_hash": HASH, "machine": assignment["machine"],
            "pid": 123, "start_ticks": 456, "start_time": "test-start", "end_time": "test-end", "result": result}
    if "expected_config" in assignment:
        manifest.update(config=assignment["expected_config"], device=assignment["device"],
                        config_path=str(Path(assignment["repo"]) / assignment["config"]))
    return manifest


def evidence_for(assignment, mode):
    return {"completion.json": completion(assignment, mode), "launcher.json": {"pid": 123, "start_ticks": 456}}


def paired_plan():
    methods = {"sarl": "configs/sarl-short.yaml", "set_event_critic": "configs/event-critic-short.yaml",
               "action_exchange": "configs/action-exchange-short.yaml"}
    assignments = [dict(a, method=method, lane="school" + str(a["seed"]))
                   for a in plan()["assignments"] for method in methods]
    return dict(methods=methods, assignments=assignments,
                budget=dict(il_episodes=3000, il_epochs=50, train_episodes=2000, train_batches=100, batch_size=100))


def loaded(data, directory):
    filename = Path(directory) / "input-plan.json"
    filename.write_text(json.dumps(data))
    return load_plan(filename)


class SuiteTests(unittest.TestCase):
    def test_real_detached_wrapper_exit_and_launcher_identity(self):
        artifacts = ROOT / ".artifacts"
        artifacts.mkdir(exist_ok=True)
        git_hash = subprocess.check_output(["git", "-C", str(ROOT), "rev-parse", "HEAD"], text=True).strip()
        for method, exit_code in ((m, e) for m in (None, "set_event_critic", "action_exchange") for e in (0, 7)):
            with self.subTest(method=method, exit_code=exit_code), tempfile.TemporaryDirectory(prefix="phase wrapper ", dir=str(artifacts)) as temporary:
                base = Path(temporary)
                repo, env, runs = base / "repo", base / "env", base / "runs"
                (repo / "scripts").mkdir(parents=True)
                (env / "bin").mkdir(parents=True)
                (env / "bin/python").symlink_to(sys.executable)
                fake = repo / "fake-worker.py"
                fake.write_text("""import argparse,json,os,pathlib,signal,sys
p=argparse.ArgumentParser(); p.add_argument('--run-dir',required=True); a,_=p.parse_known_args()
d=pathlib.Path(a.run_dir); d.mkdir(parents=True,exist_ok=False)
fields=pathlib.Path('/proc/self/stat').read_text().rsplit(')',1)[1].split()
record={'pid':os.getpid(),'start_ticks':int(fields[19]),'session':os.getsid(0),
        'nice':os.getpriority(os.PRIO_PROCESS,0),'hup_ignored':signal.getsignal(signal.SIGHUP)==signal.SIG_IGN}
(d/'fake-identity.json').write_text(json.dumps(record))
print('fake worker terminal')
raise SystemExit(EXIT_CODE)
""".replace("EXIT_CODE", str(exit_code)))
                entry = repo / ({"set_event_critic": "p4/prototypes/event_critic/run.sh",
                                 "action_exchange": "p4/prototypes/action_exchange/run.sh"}.get(method, "scripts/train.sh"))
                entry.parent.mkdir(parents=True, exist_ok=True)
                entry.write_text("#!/usr/bin/env bash\nexec " + shlex.join([sys.executable, str(fake)]) + ' "$@"\n')
                entry.chmod(0o755)
                assignment = dict(seed=42, machine="local", device="cpu", repo=str(repo), env=str(env), run_root=str(runs))
                if method:
                    assignment.update(method=method, config="configs/fake-short.yaml")
                result = subprocess.run(phase_command(assignment, "train", git_hash), capture_output=True, text=True, timeout=10)
                self.assertEqual(result.returncode, exit_code, result.stderr)
                directory = phase_path(assignment, "train")
                launcher_path = Path(str(directory) + ".launcher.json")
                launcher = json.loads(launcher_path.read_text())
                actual = json.loads((directory / "fake-identity.json").read_text())
                self.assertEqual(launcher, {k: actual[k] for k in ("pid", "start_ticks")})
                self.assertEqual(actual["session"], actual["pid"])
                self.assertEqual(actual["nice"], 19)
                self.assertTrue(actual["hup_ignored"])
                log = Path(str(directory) + ".launch.log")
                self.assertIn("fake worker terminal", log.read_text())
                original = log.read_bytes(), launcher_path.read_bytes()
                duplicate = subprocess.run(phase_command(assignment, "train", git_hash), capture_output=True, text=True, timeout=10)
                self.assertEqual(duplicate.returncode, 73)
                self.assertEqual((log.read_bytes(), launcher_path.read_bytes()), original)

    def test_real_short_subprocess_preserves_transport_log_and_evidence(self):
        a = plan()["assignments"][0]
        with tempfile.TemporaryDirectory() as temporary:
            output = Path(temporary)
            evidence = evidence_for(a, "train")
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
            return 0, evidence_for(a, mode)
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
            return 0, evidence_for(a, mode)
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
            normalized = load_plan(path)
            self.assertEqual(normalized["config"], data["config"])
            self.assertEqual(normalized["assignments"][0]["expected_config"]["training"]["train_episodes"], 10000)
            command = phase_command(data["assignments"][0], "train", HASH)
            self.assertIn("scripts/train.sh", command[-1])
            self.assertIn("nice -n 19", command[-1])
            self.assertNotIn("python -m p4.run", command[-1])
            data["assignments"][0]["run_root"] = "/tmp/not-authorized"
            path.write_text(json.dumps(data))
            with self.assertRaises(ValueError):
                load_plan(path)

    def test_paired_plan_three_lanes_real_short_processes_and_exact_coverage(self):
        calls = []
        with tempfile.TemporaryDirectory() as temporary:
            configuration = loaded(paired_plan(), temporary)
            output = Path(temporary) / "paired"
            self.assertEqual(len({str(phase_path(a, "train")) for a in configuration["assignments"]}), 9)
            def command(a, mode, git_hash):
                calls.append((a["method"], a["seed"], mode))
                return [sys.executable, "-c", "print('short real fake worker')"]
            def evidence(a, mode):
                return evidence_for(a, mode)
            with patch("p4.suite.phase_command", side_effect=command), patch("p4.suite.read_evidence", side_effect=evidence):
                suite = Suite(configuration, output, HASH)
                self.assertEqual(suite.run(), 0)
            self.assertEqual(len(calls), 18)
            self.assertEqual(len(set(calls)), 18)
            for seed in (42, 47, 48):
                self.assertEqual([(m, phase) for m, s, phase in calls if s == seed],
                                 [(m, phase) for m in configuration["methods"] for phase in ("train", "eval")])
            self.assertTrue(verify_suite_counts(suite.status, configuration["expectation"]))
            self.assertEqual(verify_completion(output, 0)["state"], "COMPLETED")
            self.assertEqual(suite.status["completed_train_runs"], 9)
            self.assertEqual(suite.status["completed_eval_runs"], 9)
            self.assertEqual(suite.status["completed_scenes"], 54)
            bad = copy.deepcopy(suite.status)
            bad["results"][0] = copy.deepcopy(bad["results"][2])
            self.assertFalse(verify_suite_counts(bad, configuration["expectation"]))
            bad = copy.deepcopy(suite.status)
            next(r for r in bad["results"] if r["mode"] == "eval")["result"]["scenes"][0]["counts"]["ReachGoal"] -= 1
            self.assertFalse(verify_suite_counts(bad, configuration["expectation"]))
            bad = copy.deepcopy(suite.status)
            bad["by_method"]["sarl"]["completed_eval_seeds"] = [42, 42, 48]
            self.assertFalse(verify_suite_counts(bad, configuration["expectation"]))

    def test_paired_identity_budget_config_and_information_fail_closed(self):
        with tempfile.TemporaryDirectory() as temporary:
            original = paired_plan()
            for mutation in (lambda p: p["assignments"].pop(),
                             lambda p: p["assignments"].append(copy.deepcopy(p["assignments"][0])),
                             lambda p: p["assignments"][1].update(env="/home/poult/Jasper的文档/paper4/other/jasper_p4"),
                             lambda p: p["budget"].update(train_episodes=10000),
                             lambda p: p["methods"].update(set_event_critic="configs/event-critic.yaml")):
                bad = copy.deepcopy(original)
                mutation(bad)
                with self.assertRaises(ValueError):
                    loaded(bad, temporary)
            configuration = loaded(original, temporary)
            for a in configuration["assignments"]:
                good = completion(a, "train")
                self.assertEqual(validate_completion(good, a, "train", HASH)["rl_episodes"], 2000)
                bad = copy.deepcopy(good)
                bad["result"]["rl_episodes"] = 10000
                with self.assertRaises(ValueError):
                    validate_completion(bad, a, "train", HASH)
                bad = copy.deepcopy(good)
                bad["config"]["training"]["train_batches"] = 99
                with self.assertRaises(ValueError):
                    validate_completion(bad, a, "train", HASH)
                command = phase_command(a, "eval", HASH)[-1]
                self.assertIn(a["config"], command)
                self.assertIn(str(phase_path(a, "train") / "model"), command)

    def test_successful_transport_with_wrong_launcher_pid_is_failure(self):
        def fake(a, mode, git_hash, output):
            evidence = evidence_for(a, mode)
            evidence["launcher.json"]["start_ticks"] += 1
            return 0, evidence
        with tempfile.TemporaryDirectory() as temporary, patch("p4.suite.execute_phase", side_effect=fake) as execution:
            suite = Suite(plan(), Path(temporary) / "suite", HASH)
            self.assertEqual(suite.run(), 1)
            self.assertEqual(execution.call_count, 1)
            self.assertEqual(suite.status["completed_train_runs"], 0)


if __name__ == "__main__":
    unittest.main()

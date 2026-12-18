import copy
import json
import random
import tempfile
import unittest
from collections import namedtuple
from pathlib import Path
from types import SimpleNamespace

from p4.trace import Trace, _clearance


ActionXY = namedtuple("ActionXY", "vx vy")
ReachGoal = type("ReachGoal", (), {})
Collision = type("Collision", (), {})
Nothing = type("Nothing", (), {})


def agent(x, y, gx=2.0, gy=0.0):
    return SimpleNamespace(px=x, py=y, vx=0.0, vy=0.0, radius=0.3,
                           gx=gx, gy=gy, v_pref=1.0, theta=0.0)


def environment():
    robot = agent(0.0, 0.0)
    robot.policy = SimpleNamespace(query_env=True, action_values=[0.0, 0.5],
                                   action_space=[ActionXY(0.0, 0.0), ActionXY(1.0, 0.0)],
                                   model=SimpleNamespace(attention_weights=[1.0]))
    return SimpleNamespace(robot=robot, humans=[agent(1.0, 1.0)],
                           states=[], global_time=0.0, time_step=0.25)


def advance(env, robot_xy, human_xy):
    env.states.append([copy.deepcopy(env.robot), copy.deepcopy(env.humans)])
    env.robot.px, env.robot.py = robot_xy
    env.humans[0].px, env.humans[0].py = human_xy
    env.global_time += env.time_step


class TraceTests(unittest.TestCase):
    def test_realized_swept_crossing_not_endpoint_only(self):
        def s(x, y):
            return {"px": x, "py": y, "radius": 0.3}
        self.assertAlmostEqual(_clearance(s(0, 0), s(2, 0), s(1, 1), s(1, -1)), -0.6)
        self.assertAlmostEqual(_clearance(s(0, 0), s(0, 0), s(2, 0), s(2, 0)), 1.4)

    def test_failure_has_full_terminal_step_without_side_effects(self):
        with tempfile.TemporaryDirectory() as temporary:
            env = environment()
            output = Path(temporary) / "episodes.jsonl"
            trace = Trace(env, output)
            trace.begin(3, "circle5")
            advance(env, (2.0, 0.0), (1.0, -1.0))
            snapshot = copy.deepcopy(vars(env))
            rng = random.getstate()
            trace.step(ActionXY(8.0, 0.0), -0.25, True, Collision())
            result = trace.finish()
            self.assertEqual(vars(env), snapshot)
            self.assertEqual(random.getstate(), rng)
            self.assertEqual(result["outcome"], "Collision")
            self.assertEqual(result["steps"], 1)
            self.assertEqual(result["path_length"], 2.0)
            self.assertAlmostEqual(result["min_realized_swept_clearance"], -0.6)
            self.assertEqual(result["mechanism"], "UNCLASSIFIED")
            data = json.loads(Path(result["trajectory"]).read_text())
            self.assertTrue(data["steps"][-1]["done"])
            self.assertEqual(data["steps"][0]["candidate_scores"], [0.0, 0.5])
            self.assertEqual(data["steps"][0]["humans_before"][0]["py"], 1.0)
            self.assertEqual(data["steps"][0]["humans_after"][0]["py"], -1.0)
            self.assertEqual(json.loads(output.read_text()), result)
            with self.assertRaises(ValueError):
                Trace(env, output).begin(3, "circle5")

    def test_reset_success_then_failure_preserves_cases(self):
        with tempfile.TemporaryDirectory() as temporary:
            env = environment()
            output = Path(temporary) / "episodes.jsonl"
            trace = Trace(env, output)
            trace.begin(0, "circle5")
            advance(env, (2.0, 0.0), (1.0, 1.0))
            trace.step(ActionXY(8.0, 0.0), 1.0, True, ReachGoal())
            self.assertIsNone(trace.finish()["trajectory"])
            self.assertFalse((Path(temporary) / "episodes-failures").exists())
            env.states, env.global_time = [], 0.0
            env.robot.px, env.robot.py = 0.0, 0.0
            trace.begin(1, "circle5")
            advance(env, (0.0, 0.0), (1.0, 1.0))
            trace.step(ActionXY(0.0, 0.0), 0.0, False, Nothing())
            advance(env, (-1.0, 0.0), (1.0, 1.0))
            trace.step(ActionXY(-4.0, 0.0), 0.0, True, type("Timeout", (), {})())
            result = trace.finish()
            self.assertEqual(result["stationary_steps"], 1)
            self.assertEqual(result["retreat_steps"], 1)
            self.assertEqual(len(output.read_text().splitlines()), 2)

    def test_missing_steps_and_nonterminal_finish_fail(self):
        with tempfile.TemporaryDirectory() as temporary:
            env = environment()
            trace = Trace(env, Path(temporary) / "episodes.jsonl")
            trace.begin(0, "circle5")
            with self.assertRaises(RuntimeError):
                trace.finish()
            advance(env, (0.0, 0.0), (1.0, 1.0))
            advance(env, (0.0, 0.0), (1.0, 1.0))
            with self.assertRaises(RuntimeError):
                trace.step(ActionXY(0.0, 0.0), 0.0, False, Nothing())

    def test_nonfinite_observation_is_not_recorded_as_zero(self):
        with tempfile.TemporaryDirectory() as temporary:
            env = environment()
            trace = Trace(env, Path(temporary) / "episodes.jsonl")
            trace.begin(0, "circle5")
            advance(env, (float("nan"), 0.0), (1.0, 1.0))
            with self.assertRaises(ValueError):
                trace.step(ActionXY(0.0, 0.0), 0.0, False, Nothing())
            self.assertEqual(trace.steps, [])


if __name__ == "__main__":
    unittest.main()

"""Observe upstream episodes without querying or changing the simulator."""

import json
import math
from pathlib import Path


STATE_FIELDS = ("px", "py", "vx", "vy", "radius", "gx", "gy", "v_pref", "theta")


def _state(agent):
    return {name: float(getattr(agent, name)) for name in STATE_FIELDS}


def _goal(state):
    return math.hypot(state["gx"] - state["px"], state["gy"] - state["py"])


def _clearance(robot0, robot1, human0, human1):
    x, y = human0["px"] - robot0["px"], human0["py"] - robot0["py"]
    dx = human1["px"] - robot1["px"] - x
    dy = human1["py"] - robot1["py"] - y
    length2 = dx * dx + dy * dy
    u = max(0.0, min(1.0, -(x * dx + y * dy) / length2)) if length2 else 0.0
    return math.hypot(x + u * dx, y + u * dy) - robot0["radius"] - human0["radius"]


class Trace:
    def __init__(self, env, output_path):
        self.env = env
        self.output = Path(output_path)
        self.output.parent.mkdir(parents=True, exist_ok=True)
        self.completed = set()
        if self.output.exists():
            with self.output.open() as stream:
                for line in stream:
                    row = json.loads(line)
                    self.completed.add((row["scene"], row["case_id"]))
        self.active = False

    def begin(self, case_id, scene):
        if self.active:
            raise RuntimeError("Finish the previous episode before begin")
        if not isinstance(case_id, int) or case_id < 0:
            raise ValueError("case_id must be a nonnegative integer")
        if not isinstance(scene, str) or not scene or any(c not in "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-" for c in scene):
            raise ValueError("scene must be a simple identifier")
        if (scene, case_id) in self.completed:
            raise ValueError("Refusing a duplicate episode")
        self.case_id, self.scene = case_id, scene
        self.initial = _state(self.env.robot)
        self.steps = []
        self.active = True

    def step(self, action, reward, done, info):
        if not self.active or (self.steps and self.steps[-1]["done"]):
            raise RuntimeError("step requires an active, unfinished episode")
        if len(self.env.states) != len(self.steps) + 1:
            raise RuntimeError("Trace must observe every upstream step, after reset")
        robot0, humans0 = self.env.states[-1]
        if len(humans0) != len(self.env.humans):
            raise RuntimeError("Human count changed within an episode")
        policy = self.env.robot.policy
        scores = getattr(policy, "action_values", None)
        weights = getattr(policy.model, "attention_weights", None) if hasattr(policy, "model") else None
        row = {
            "step": len(self.steps), "time": float(self.env.global_time),
            "robot_before": _state(robot0), "robot_after": _state(self.env.robot),
            "humans_before": [_state(h) for h in humans0],
            "humans_after": [_state(h) for h in self.env.humans],
            "action": {k: float(v) for k, v in action._asdict().items()},
            "reward": float(reward), "done": bool(done), "info": type(info).__name__,
            "candidate_scores": None if scores is None else [float(v) for v in scores],
            "last_evaluated_candidate_attention": None if weights is None else [float(v) for v in weights],
        }
        json.dumps(row, allow_nan=False)
        self.steps.append(row)

    def finish(self):
        if not self.active or not self.steps or not self.steps[-1]["done"]:
            raise RuntimeError("finish requires an observed terminal step")
        outcome = self.steps[-1]["info"]
        if outcome not in ("ReachGoal", "Collision", "Timeout"):
            raise ValueError("Unknown terminal outcome: " + outcome)
        path, moving, retreat, turnbacks = 0.0, 0, 0, 0
        previous_motion = None
        clearances = []
        goals = [_goal(self.initial)]
        for step in self.steps:
            before, after = step["robot_before"], step["robot_after"]
            motion = (after["px"] - before["px"], after["py"] - before["py"])
            distance = math.hypot(*motion)
            path += distance
            if distance > 1e-8:
                moving += 1
                retreat += _goal(after) > _goal(before) + 1e-9
                if previous_motion is not None:
                    turnbacks += motion[0] * previous_motion[0] + motion[1] * previous_motion[1] < -1e-12
                previous_motion = motion
            goals.append(_goal(after))
            clearances.extend(_clearance(before, after, h0, h1)
                              for h0, h1 in zip(step["humans_before"], step["humans_after"]))
        summary = {
            "case_id": self.case_id, "scene": self.scene, "outcome": outcome,
            "steps": len(self.steps), "time": self.steps[-1]["time"],
            "path_length": path, "initial_goal_distance": goals[0],
            "final_goal_distance": goals[-1], "min_goal_distance": min(goals),
            "moving_steps": moving, "stationary_steps": len(self.steps) - moving,
            "retreat_steps": retreat, "turnbacks": turnbacks,
            "min_realized_swept_clearance": min(clearances) if clearances else None,
            "mechanism": "UNCLASSIFIED", "trajectory": None,
        }
        if outcome != "ReachGoal":
            directory = self.output.parent / (self.output.stem + "-failures")
            directory.mkdir(exist_ok=True)
            destination = directory / (self.scene + "-" + str(self.case_id) + ".json")
            action_space = getattr(self.env.robot.policy, "action_space", None)
            data = {
                "case_id": self.case_id, "scene": self.scene,
                "time_step": float(self.env.time_step),
                "query_env": getattr(self.env.robot.policy, "query_env", None),
                "action_space": None if action_space is None else [{k: float(v) for k, v in a._asdict().items()} for a in action_space],
                "steps": self.steps,
            }
            serialized = json.dumps(data, allow_nan=False)
            with destination.open("x") as stream:
                stream.write(serialized + "\n")
            summary["trajectory"] = str(destination)
        with self.output.open("a") as stream:
            stream.write(json.dumps(summary, allow_nan=False) + "\n")
        self.completed.add((self.scene, self.case_id))
        self.active = False
        return summary

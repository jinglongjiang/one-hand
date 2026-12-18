"""Whole-crowd, same-time replay; never maximize a realized multi-step return."""

from dataclasses import dataclass
import math

import numpy as np

from crowd_sim.envs.utils.action import ActionXY
from crowd_sim.envs.utils.state import FullState, JointState, ObservableState
from crowd_sim.envs.utils.utils import point_to_segment_dist


@dataclass(frozen=True)
class State:
    robot: tuple
    humans: tuple
    time: float

    def joint(self):
        return JointState(FullState(*self.robot), [ObservableState(*h) for h in self.humans])


def state_from_agents(robot, humans, time):
    return State(tuple(getattr(robot, key) for key in
                       ('px', 'py', 'vx', 'vy', 'radius', 'gx', 'gy', 'v_pref', 'theta')),
                 tuple(tuple(getattr(h, key) for key in ('px', 'py', 'vx', 'vy', 'radius'))
                       for h in humans), time)


@dataclass(frozen=True)
class Rules:
    dt: float
    time_limit: float
    collision_penalty: float
    success_reward: float
    discomfort_dist: float
    discomfort_penalty_factor: float

    @classmethod
    def from_env(cls, env):
        if env.robot.visible or env.robot.kinematics != 'holonomic':
            raise ValueError('Exchange requires invisible, holonomic dynamics')
        return cls(env.time_step, env.time_limit, env.collision_penalty, env.success_reward,
                   env.discomfort_dist, env.discomfort_penalty_factor)


@dataclass(frozen=True)
class Transition:
    state: State
    action: ActionXY
    next_state: State
    reward: float
    done: bool
    outcome: str


def step(state, action, next_humans, rules):
    """Match CrowdSim.step: old-human-velocity sweep, then new-human-position update."""
    if not isinstance(action, ActionXY):
        raise ValueError('Only native holonomic actions are supported')
    if len(next_humans) != len(state.humans) or not state.humans:
        raise ValueError('A whole next crowd frame is required')
    if any(h[4] != n[4] for h, n in zip(state.humans, next_humans)):
        raise ValueError('Crowd identity/radius changed between frames')
    px, py, _, _, radius, gx, gy, v_pref, theta = state.robot
    next_robot = (px + action.vx * rules.dt, py + action.vy * rules.dt,
                  action.vx, action.vy, radius, gx, gy, v_pref, theta)
    clearance = min(point_to_segment_dist(h[0] - px, h[1] - py,
                    h[0] - px + (h[2] - action.vx) * rules.dt,
                    h[1] - py + (h[3] - action.vy) * rules.dt, 0, 0) - h[4] - radius
                    for h in state.humans)
    if state.time >= rules.time_limit - 1:
        reward, done, outcome = 0.0, True, 'Timeout'
    elif clearance < 0:
        reward, done, outcome = rules.collision_penalty, True, 'Collision'
    elif np.linalg.norm(np.array(next_robot[:2]) - np.array((gx, gy))) < radius:
        reward, done, outcome = rules.success_reward, True, 'ReachGoal'
    elif clearance < rules.discomfort_dist:
        reward = (clearance - rules.discomfort_dist) * rules.discomfort_penalty_factor * rules.dt
        done, outcome = False, 'Danger'
    else:
        reward, done, outcome = 0.0, False, 'Nothing'
    return Transition(state, action, State(next_robot, tuple(next_humans), state.time + rules.dt),
                      float(reward), done, outcome)


def sample_actions(action_space, rng, arm):
    """Called before env.step; has no access to any future crowd frame."""
    if arm not in ('exchange', 'visited', 'random_fork'):
        raise ValueError('Unknown replay arm')
    a, b, d, e = (rng.choice(action_space) for _ in range(4))
    c = ActionXY(0, 0)
    other = (d, e, c) if arm == 'random_fork' else (b, a, c)
    return (a, b, c), other


def rollout(state, frames, actions, rules):
    if len(frames) != len(actions) + 1 or tuple(frames[0]) != state.humans:
        raise ValueError('A branch must preserve the original whole-crowd time slices')
    transitions = []
    for action, next_humans in zip(actions, frames[1:]):
        transition = step(state, action, next_humans, rules)
        transitions.append(transition)
        state = transition.next_state
        if transition.done:
            break
    return transitions


def merge_certificate(left, right, atol=1e-12):
    if len(left) != 3 or len(right) != 3 or any(t.done for t in left + right):
        return {'eligible': False, 'merged': False, 'max_error': None}
    x, y = left[-1].next_state, right[-1].next_state
    a = x.robot + (x.time,) + tuple(v for h in x.humans for v in h)
    b = y.robot + (y.time,) + tuple(v for h in y.humans for v in h)
    error = max(abs(v - w) for v, w in zip(a, b))
    return {'eligible': True, 'merged': len(a) == len(b) and error <= atol, 'max_error': error}


def bellman_backup(state, next_humans, actions, rules, gamma, value_fn):
    """Only one next crowd slice enters this scalar max; terminal values are masked."""
    transitions = [step(state, action, next_humans, rules) for action in actions]
    if not transitions or not 0 <= gamma <= 1:
        raise ValueError('Invalid action set or discount')
    values = list(value_fn([t.next_state for t in transitions]))
    if len(values) != len(transitions) or not all(math.isfinite(v) for v in values):
        raise ValueError('Invalid target values')
    gamma_bar = gamma ** (rules.dt * state.robot[7])
    scores = [t.reward + (0 if t.done else gamma_bar * v) for t, v in zip(transitions, values)]
    best = max(range(len(scores)), key=scores.__getitem__)
    return scores[best], best, transitions, scores

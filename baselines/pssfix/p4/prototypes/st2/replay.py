"""Episode-local replay for state-value and candidate-conditioned learners."""
from dataclasses import dataclass
import math
import random
import time

import torch
from crowd_sim.envs.utils.state import JointState


@dataclass
class Transition:
    history: torch.Tensor
    query: torch.Tensor | None
    reward: float

    def __post_init__(self):
        if (not isinstance(self.history, torch.Tensor) or self.history.ndim != 3
                or self.history.shape[0] != 3 or self.history.shape[1] < 1
                or self.history.shape[2] != 13 or not torch.isfinite(self.history).all()):
            raise ValueError('history must be finite with shape [3, N, 13], N >= 1')
        self.history = self.history.detach().clone()
        if self.query is not None:
            if not isinstance(self.query, torch.Tensor) or not torch.isfinite(self.query).all():
                raise ValueError('query must be a finite tensor')
            self.query = self.query.detach().clone()
        self.reward = float(self.reward)
        if not math.isfinite(self.reward):
            raise ValueError('reward must be finite')


def continuation_labels(rewards, discount, next_values=None):
    """Return G_t or r_t + discount*V_{t+1}; last reward is terminal.

    Each call covers exactly one complete episode or one suffix of it. For TD,
    next_values contains one value per nonterminal reward, in matching order.
    """
    if not math.isfinite(discount) or not 0 <= discount <= 1:
        raise ValueError('discount must be finite and between zero and one')
    labels = [float(r) for r in rewards]
    if any(not math.isfinite(r) for r in labels):
        raise ValueError('rewards must be finite')
    if next_values is None:
        for i in range(len(labels) - 2, -1, -1):
            labels[i] += discount * labels[i + 1]
    else:
        values = [float(v) for v in next_values]
        if len(values) != max(0, len(labels) - 1) or any(not math.isfinite(v) for v in values):
            raise ValueError('next_values must contain one finite value per nonterminal reward')
        for i, value in enumerate(values):
            labels[i] += discount * value
    if any(not math.isfinite(value) for value in labels):
        raise ValueError('nonfinite continuation label')
    return labels


@torch.no_grad()
def collect_episode(env, policy, model, case, *, expert=None, epsilon=0.0):
    """Observe once before each executed action, including teacher actions."""
    if not 0 <= epsilon <= 1:
        raise ValueError('epsilon must be between zero and one')
    observation = env.reset('train', case)
    policy.reset()
    if model is not None:
        model.eval()
    trajectory, decision_seconds = [], []
    greedy_actions = 0
    while True:
        joint = JointState(env.robot.get_full_state(), observation)
        start = time.perf_counter()
        history = policy.observe(joint)
        if expert is not None:
            action = expert.predict(joint)
        elif random.random() < epsilon:
            action = random.choice(policy.candidates(joint))
        else:
            decision_history = history.to(getattr(policy, 'device', history.device))
            actions, scores = policy.score(model, decision_history, joint)
            if not torch.isfinite(scores).all():
                raise ValueError('nonfinite action score')
            action = actions[scores.argmax().item()]
            greedy_actions += 1
        decision_seconds.append(time.perf_counter() - start)
        query = policy.successors(joint, [action])[0][0] if hasattr(policy, 'successors') else None
        observation, reward, done, info = env.step(action)
        trajectory.append(Transition(history, query, reward))
        if done:
            return trajectory, type(info).__name__, greedy_actions, decision_seconds


@torch.no_grad()
def replay_rows(trajectory, outcome, discount, target=None):
    """State-value samples (H_t, label), with no samples from timeouts."""
    if outcome == 'Timeout':
        return []
    if outcome not in ('ReachGoal', 'Collision'):
        raise ValueError(f'unexpected outcome {outcome}')
    rewards = [row.reward for row in trajectory]
    if target is not None:
        target.eval()
        target.requires_grad_(False)
    if target is None or len(trajectory) <= 1:
        labels = continuation_labels(rewards, discount)
    else:
        histories = torch.stack([row.history for row in trajectory[1:]])
        parameter = next(target.parameters(), None)
        if parameter is not None:
            histories = histories.to(device=parameter.device, dtype=parameter.dtype)
        values = target(histories)
        if values.shape != (len(trajectory) - 1,):
            raise ValueError('target must return one value per history')
        labels = continuation_labels(rewards, discount, values.tolist())
    return [(row.history.detach().clone(), label) for row, label in zip(trajectory, labels)]

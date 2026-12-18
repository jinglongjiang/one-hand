"""Add matched-budget replay to upstream SARL; architecture and execution stay native."""

import json
from dataclasses import asdict
from pathlib import Path
import random
import time

import torch
from crowd_nav.utils.explorer import Explorer

from .numerics import Rules, bellman_backup, merge_certificate, rollout, sample_actions, state_from_agents


class ExchangeExplorer(Explorer):
    def __init__(self, *args, arm, replay_seed, audit_path, **kwargs):
        super().__init__(*args, **kwargs)
        self.arm = arm
        self.replay_rng = random.Random(replay_seed)
        self.audit_path = Path(audit_path)
        self.plans = {}

    def run_k_episodes(self, k, phase, update_memory=False, imitation_learning=False, **kwargs):
        if not update_memory or imitation_learning:
            return super().run_k_episodes(k, phase, update_memory, imitation_learning, **kwargs)
        env = self.env.unwrapped
        Rules.from_env(env)
        if len(env.humans) != 5 or not self.target_policy.query_env:
            raise ValueError('Replay training is frozen to five people and query_env=true')
        if self.target_policy.action_space is None:
            self.target_policy.build_action_space(self.robot.v_pref)
        original = env.step

        def capture(action, update=True):
            if update:
                index = len(env.states)
                if index == 0:
                    self.plans = {}
                if index % 3 == 0:
                    self.plans[index] = sample_actions(self.target_policy.action_space, self.replay_rng, self.arm)
            return original(action, update=update)

        env.step = capture
        try:
            return super().run_k_episodes(k, phase, update_memory, imitation_learning, **kwargs)
        finally:
            env.step = original

    def update_memory(self, states, actions, rewards, imitation_learning=False):
        super().update_memory(states, actions, rewards, imitation_learning)
        if imitation_learning:
            return
        env = self.env.unwrapped
        rules = Rules.from_env(env)
        if len(env.states) != len(states):
            raise ValueError('Native and replay trajectory lengths differ')
        trajectory = [state_from_agents(r, h, i * rules.dt) for i, (r, h) in enumerate(env.states)]
        trajectory.append(state_from_agents(env.robot, env.humans, env.global_time))
        stats = dict(arm=self.arm, base_samples=len(states), added_samples=0, windows=0,
                     eligible_merges=0, certified_merges=0, generated_transitions=0,
                     terminal_transitions=0, terminal_candidates=0, target_forward_batches=0,
                     target_state_evaluations=0, analytic_transitions=0, fallback_visited_slots=0,
                     novel_source_slots=0, unique_novel_sources=0, reward_different_windows=0,
                     max_merge_error=0.0, retained_terminal_transitions=[])
        unique_sources = set()
        started = time.monotonic()

        def values(batch):
            inputs = torch.stack([self.target_policy.transform(s.joint()) for s in batch])
            with torch.no_grad():
                return self.target_model(inputs).reshape(-1).tolist()

        for index, plan in sorted(self.plans.items()):
            # Incomplete original windows are retained in ordinary replay, never extrapolated.
            if index + 3 >= len(trajectory):
                continue
            actual = trajectory[index:index + 4]
            frames = [s.humans for s in actual]
            branches = [rollout(actual[0], frames, sequence, rules) for sequence in plan]
            certificate = merge_certificate(*branches)
            if self.arm != 'random_fork' and certificate['eligible'] and not certificate['merged']:
                raise ValueError('Same-time exchange failed its endpoint certificate')
            stats['windows'] += 1
            stats['eligible_merges'] += int(certificate['eligible'])
            stats['certified_merges'] += int(certificate['merged'])
            stats['max_merge_error'] = max(stats['max_merge_error'], certificate['max_error'] or 0)
            stats['reward_different_windows'] += int([t.reward for t in branches[0]] !=
                                                      [t.reward for t in branches[1]])
            for branch in branches:
                stats['generated_transitions'] += len(branch)
                stats['terminal_transitions'] += sum(t.done for t in branch)
                stats['retained_terminal_transitions'].extend(asdict(t) for t in branch if t.done)
                # Six slots/window for every arm; early terminals keep their source slot.
                for offset in range(3):
                    generated = self.arm != 'visited' and offset < len(branch)
                    source = branch[offset].state if generated else actual[offset]
                    stats['fallback_visited_slots'] += int(self.arm != 'visited' and not generated)
                    stats['novel_source_slots'] += int(source != actual[offset])
                    if source != actual[offset]:
                        unique_sources.add(source)
                    value, _, candidates, _ = bellman_backup(source, frames[offset + 1],
                        self.target_policy.action_space, rules, self.gamma, values)
                    stats['terminal_candidates'] += sum(t.done for t in candidates)
                    stats['target_forward_batches'] += 1
                    stats['target_state_evaluations'] += len(candidates)
                    stats['added_samples'] += 1
                    self.memory.push((self.target_policy.transform(source.joint()),
                                      torch.tensor([value], device=self.device)))
            stats['analytic_transitions'] = stats['generated_transitions'] + stats['target_state_evaluations']
        stats['elapsed_seconds'] = time.monotonic() - started
        stats['unique_novel_sources'] = len(unique_sources)
        stats['target_refresh'] = 'upstream target snapshot; scalar labels cached at replay insertion in every arm'
        with self.audit_path.open('a') as stream:
            stream.write(json.dumps(stats, allow_nan=False) + '\n')

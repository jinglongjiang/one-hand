from dataclasses import replace
import random
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from crowd_nav.utils.memory import ReplayMemory
from crowd_nav.utils.trainer import Trainer
from crowd_sim.envs.utils.action import ActionXY

from p4.prototypes.action_exchange.learning import ExchangeExplorer
from p4.prototypes.action_exchange.numerics import (Rules, State, bellman_backup, merge_certificate,
                                                   rollout, sample_actions, step, state_from_agents)
from p4.prototypes.action_exchange.smoke import make_env, run_audit


class ActionExchangeTests(unittest.TestCase):
    def setUp(self):
        self.rules = Rules(.25, 25, -.25, 1, .2, .5)
        self.state = State((0., 0., 0., 0., .3, 0., 4., 1., 1.57),
                           tuple((5. + i, 5., 0., 0., .3) for i in range(5)), 0.)
        self.actions = (ActionXY(1, 0), ActionXY(0, 1), ActionXY(0, 0))

    def test_hindsight_max_is_optimistic(self):
        # The hidden bit is revealed after the root action; precommitted actions each return 1/2.
        returns = np.array([[1., 0.], [0., 1.]])
        self.assertEqual(returns.max(axis=1).mean(), 1.)
        self.assertEqual(returns.mean(axis=0).max(), .5)
        self.assertEqual(returns.max(axis=1).mean() - returns.mean(axis=0).max(), .5)

    def test_same_time_merge_needs_the_common_last_action(self):
        frames = [self.state.humans] * 4
        left = rollout(self.state, frames, self.actions, self.rules)
        right = rollout(self.state, frames, (self.actions[1], self.actions[0], self.actions[2]), self.rules)
        self.assertEqual(left[1].next_state.robot[:2], right[1].next_state.robot[:2])
        self.assertNotEqual(left[1].next_state.robot[2:4], right[1].next_state.robot[2:4])
        self.assertTrue(merge_certificate(left, right)['merged'])

    def test_equal_action_order_is_equivalent(self):
        action = self.actions[0]
        left = rollout(self.state, [self.state.humans] * 4, (action, action, self.actions[2]), self.rules)
        right = rollout(self.state, [self.state.humans] * 4, (action, action, self.actions[2]), self.rules)
        self.assertEqual(left, right)

    def test_crowd_permutation_preserves_target_and_joint_transition(self):
        humans = ((.75, 0., -.2, 0., .3),) + self.state.humans[1:]
        state = replace(self.state, humans=humans)
        permuted = replace(state, humans=tuple(reversed(humans)))
        value_fn = lambda batch: [sum(h[0] for h in s.humans) / 100 for s in batch]
        a = bellman_backup(state, humans, self.actions, self.rules, .9, value_fn)
        b = bellman_backup(permuted, permuted.humans, self.actions, self.rules, .9, value_fn)
        self.assertAlmostEqual(a[0], b[0])
        self.assertEqual(a[1], b[1])
        for left, right in zip(a[2], b[2]):
            self.assertEqual(left.next_state.humans, tuple(reversed(right.next_state.humans)))
            self.assertEqual((left.reward, left.done, left.outcome), (right.reward, right.done, right.outcome))

    def test_old_velocity_sweep_and_terminal_priority(self):
        state = replace(self.state, humans=((1., 0., -4., 0., .3),) + self.state.humans[1:])
        next_humans = ((1., 1., 0., 4., .3),) + self.state.humans[1:]
        collision = step(state, ActionXY(0, 0), next_humans, self.rules)
        self.assertEqual((collision.reward, collision.outcome), (-.25, 'Collision'))
        timeout = step(replace(state, time=24.), ActionXY(0, 0), next_humans, self.rules)
        self.assertEqual((timeout.reward, timeout.outcome), (0., 'Timeout'))
        goal = replace(state, robot=state.robot[:5] + (0., 0., 1., 1.57))
        self.assertEqual(step(goal, ActionXY(0, 0), next_humans, self.rules).outcome, 'Collision')

    def test_early_collision_and_goal_are_retained_not_filtered(self):
        for outcome, state in [('Collision', replace(self.state, humans=((.7, 0., 0., 0., .3),) +
                                                     self.state.humans[1:])),
                               ('ReachGoal', replace(self.state, robot=self.state.robot[:5] + (.25, 0., 1., 1.57)))]:
            branch = rollout(state, [state.humans] * 4, self.actions, self.rules)
            self.assertEqual(len(branch), 1)
            self.assertTrue(branch[0].done)
            self.assertEqual(branch[0].outcome, outcome)
            self.assertFalse(merge_certificate(branch, branch)['eligible'])
            target, _, transitions, scores = bellman_backup(state, state.humans, self.actions,
                self.rules, .9, lambda states: [100.] * len(states))
            self.assertTrue(transitions[0].done)
            self.assertEqual(scores[0], branch[0].reward)
            self.assertTrue(np.isfinite(target))

    def test_future_crowd_cannot_change_precommitted_actions(self):
        a = sample_actions(self.actions, random.Random(123), 'exchange')
        _ = rollout(self.state, [self.state.humans] * 4, a[0], self.rules)
        alternative = tuple((h[0], h[1] + 3, h[2], h[3], h[4]) for h in self.state.humans)
        _ = rollout(self.state, [self.state.humans, alternative, alternative, alternative], a[0], self.rules)
        b = sample_actions(self.actions, random.Random(123), 'exchange')
        self.assertEqual(a, b)

    def test_random_control_keeps_the_same_first_branch_across_windows(self):
        exchange_rng, fork_rng = random.Random(42), random.Random(42)
        for _ in range(4):
            exchange = sample_actions(self.actions, exchange_rng, 'exchange')
            fork = sample_actions(self.actions, fork_rng, 'random_fork')
            self.assertEqual(exchange[0], fork[0])

    def test_protocol_rejects_visible_or_nonholonomic(self):
        env = make_env()
        env.robot.visible = True
        with self.assertRaises(ValueError):
            Rules.from_env(env)
        env.robot.visible = False
        env.robot.kinematics = 'unicycle'
        with self.assertRaises(ValueError):
            Rules.from_env(env)

    def test_native_five_person_transition_and_scalar_target(self):
        result = run_audit(cases=1, steps=6)
        self.assertEqual(result['windows'], 2)
        self.assertEqual(result['certified_merges'], 2)
        self.assertEqual(result['action_candidate_checks'], 12 * 81)
        self.assertLessEqual(result['max_target_error'], 1e-7)

    def test_three_arms_add_equal_backup_slots_and_keep_upstream_samples(self):
        import json
        for arm in ('exchange', 'visited', 'random_fork'):
            env = make_env()
            env.reset('train', 0)
            policy = env.robot.policy
            states, rewards = [], []
            for action in self.actions:
                states.append(policy.transform(state_from_agents(env.robot, env.humans, env.global_time).joint()))
                _, reward, _, _ = env.step(action)
                rewards.append(reward)
            with tempfile.TemporaryDirectory() as directory:
                memory = ReplayMemory(100)
                audit = Path(directory) / 'audit.jsonl'
                explorer = ExchangeExplorer(env, env.robot, torch.device('cpu'), memory, policy.gamma,
                    target_policy=policy, arm=arm, replay_seed=42, audit_path=audit)
                explorer.update_target_model(policy.model)
                explorer.plans = {0: sample_actions(policy.action_space, random.Random(42), arm)}
                explorer.update_memory(states, self.actions, rewards)
                stats = json.loads(audit.read_text())
                self.assertEqual(len(memory), 9)
                self.assertEqual(stats['added_samples'], 6)
                self.assertEqual(stats['target_state_evaluations'], 6 * 81)
                self.assertEqual(stats['base_samples'], 3)

    def test_native_collision_episode_exercises_capture_replay_and_optimizer(self):
        import json
        env = make_env()
        policy = env.robot.policy
        original_reset, original_step = env.reset, env.step

        def reset_fixture(phase):
            original_reset(phase)
            env.robot.set(0, 0, 4, 4, 0, 0, 0)
            for i, human in enumerate(env.humans):
                x, y = (1.2, 0) if i == 0 else (5 + 2 * i, 5)
                human.set(x, y, x, y, 0, 0, 0)
            return [h.get_observable_state() for h in env.humans]

        def forward_action(joint):
            policy.last_state = policy.transform(joint)
            return ActionXY(1, 0)

        with tempfile.TemporaryDirectory() as directory:
            memory = ReplayMemory(100)
            audit = Path(directory) / 'audit.jsonl'
            explorer = ExchangeExplorer(env, env.robot, torch.device('cpu'), memory, policy.gamma,
                target_policy=policy, arm='exchange', replay_seed=42, audit_path=audit)
            explorer.update_target_model(policy.model)
            with patch.object(env, 'reset', side_effect=reset_fixture), patch.object(policy, 'predict',
                                                                                   side_effect=forward_action):
                explorer.run_k_episodes(1, 'train', update_memory=True)
            stats = json.loads(audit.read_text())
            self.assertEqual(len(env.states), 3)
            self.assertEqual(env.step, original_step)
            self.assertEqual(stats['added_samples'], 6)
            self.assertEqual(stats['target_state_evaluations'], 486)
            self.assertEqual(memory[2][1].item(), -.25)
            before = [p.detach().clone() for p in policy.model.parameters()]
            trainer = Trainer(policy.model, memory, torch.device('cpu'), batch_size=8)
            trainer.set_learning_rate(.001)
            loss = trainer.optimize_batch(1)
            self.assertTrue(np.isfinite(loss))
            self.assertTrue(any(not torch.equal(a, b) for a, b in zip(before, policy.model.parameters())))


if __name__ == '__main__':
    unittest.main()

import math
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'third_party/CrowdNav'))

import torch

from crowd_nav.utils.memory import ReplayMemory
from crowd_sim.envs.utils.action import ActionXY
from crowd_sim.envs.utils.state import FullState
from p4.prototypes.event_critic.learning import (EventExplorer, EventLoss, EventTrainer,
                                               continuation, monte_carlo_components, swept_contacts, terminal_event)
from p4.prototypes.event_critic.model import ComponentView, EventValueNetwork, scalar_value


def model():
    return EventValueNetwork(13, 6, [150, 100], [100, 50], [150, 100, 100, 1],
                             [100, 100, 1], True, 1, 4)


def states(batch=2, humans=5):
    result = torch.randn(batch, humans, 13)
    result[:, :, :6] = result[:, :1, :6].clone().expand(-1, humans, -1)
    return result


class EventCriticTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def setUp(self):
        torch.manual_seed(17)

    def test_monte_carlo_matches_original_scalar_return(self):
        gamma = math.pow(0.9, 0.25)
        for success in (True, False):
            rewards = [-0.003 * (i % 4) for i in range(96)] + [1.0 if success else -0.25]
            event = terminal_event(5, success, [] if success else [0, 3], dtype=torch.float64)
            targets = monte_carlo_components(rewards, event, gamma)
            for i, target in enumerate(targets):
                composed = scalar_value(target[:-1], target[-1:]).item()
                original = sum((gamma ** (j - i)) * rewards[j] for j in range(i, len(rewards)))
                self.assertAlmostEqual(composed, original, places=12)
                self.assertAlmostEqual(target[:-1].sum().item(), 1.0, places=12)
                self.assertGreaterEqual(target[:-1].min().item(), 0.0)
                self.assertLessEqual(target[-1].item(), 0.0)
            self.assertEqual(targets[-1][-1].item(), 0.0)

    def test_td_composition_mass_and_null_discount(self):
        probabilities = torch.rand(3, 9, dtype=torch.float64)
        probabilities /= probabilities.sum(-1, keepdim=True)
        discomfort = -torch.rand(3, 1, dtype=torch.float64)
        reward = -0.012
        for gamma in (0.0, 0.974, 1.0):
            target_p, target_d = continuation(probabilities, discomfort, reward, gamma)
            torch.testing.assert_close(target_p.sum(-1), torch.ones(3, dtype=torch.float64))
            torch.testing.assert_close(target_p[:, -1], gamma * probabilities[:, -1] + 1 - gamma)
            torch.testing.assert_close(scalar_value(target_p, target_d), reward + gamma * scalar_value(probabilities, discomfort))

    def test_permutation_equivariance_scalar_value_and_loss(self):
        network = model().eval()
        x = states()
        permutation = torch.tensor([3, 0, 4, 1, 2])
        logp, d = network.log_components(x)
        permuted_logp, permuted_d = network.log_components(x[:, permutation])
        event_order = torch.cat([torch.tensor([0]), permutation + 1, torch.tensor([6])])
        torch.testing.assert_close(permuted_logp, logp[:, event_order], atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(permuted_d, d, atol=1e-6, rtol=1e-6)
        torch.testing.assert_close(network(x[:, permutation]), network(x), atol=1e-6, rtol=1e-6)
        target_p = torch.rand(2, 7)
        target_p /= target_p.sum(-1, keepdim=True)
        target_d = -torch.rand(2, 1)
        loss = EventLoss()
        original_loss = loss(torch.cat([logp, d], -1), torch.cat([target_p, target_d], -1))
        permuted_loss = loss(torch.cat([permuted_logp, permuted_d], -1),
                             torch.cat([target_p[:, event_order], target_d], -1))
        torch.testing.assert_close(original_loss, permuted_loss, atol=1e-6, rtol=1e-6)

    def test_variable_human_count_and_value_bound(self):
        network = model().eval()
        for humans in (1, 5, 10, 20):
            x = states(humans=humans)
            logp, d = network.log_components(x)
            self.assertEqual(logp.shape, (2, humans + 2))
            torch.testing.assert_close(logp.exp().sum(-1), torch.ones(2))
            self.assertTrue(torch.all(network(x) <= 1))
            self.assertTrue(torch.all(d <= 0))

    def test_uniform_contacts_respect_permutation_and_goal_priority(self):
        robot = FullState(0, 0, 0, 0, 0.3, 0, 0, 1, 0)
        human0 = FullState(0.1, 0, 0, 0, 0.3, 1, 1, 1, 0)
        human1 = FullState(-0.1, 0, 0, 0, 0.3, 1, 1, 1, 0)
        humans = [human0, human1, FullState(3, 3, 0, 0, 0.3, 1, 1, 1, 0)]
        action = ActionXY(0, 0)
        contacts = swept_contacts(robot, humans, action, 0.25)
        self.assertEqual(contacts, [0, 1])
        event = terminal_event(3, False, contacts)
        torch.testing.assert_close(event, torch.tensor([0., 0.5, 0.5, 0., 0.]))
        self.assertAlmostEqual(math.hypot(robot.px - robot.gx, robot.py - robot.gy), 0.0)
        live_robot = SimpleNamespace(visible=False, kinematics='holonomic', time_step=0.25, v_pref=1)
        env = SimpleNamespace(robot=live_robot, states=[[robot, humans]], success_reward=1, collision_penalty=-0.25)
        memory = ReplayMemory(10)
        explorer = EventExplorer(env, live_robot, torch.device('cpu'), memory=memory, gamma=0.9)
        explorer.update_memory([torch.zeros(3, 13)], [action], [-0.25])
        stored = memory[0][1]
        self.assertEqual(stored[0].item(), 0.0)
        self.assertEqual(scalar_value(stored[:-1], stored[-1:]).item(), -0.25)
        order = [2, 0, 1]
        permuted = terminal_event(3, False, swept_contacts(robot, [humans[i] for i in order], action, 0.25))
        torch.testing.assert_close(permuted[1:-1], event[1:-1][order])

    def test_upstream_trainer_updates_shared_model_with_event_targets(self):
        network = model()
        memory = ReplayMemory(16)
        x = states(batch=16)
        target = torch.cat([terminal_event(5, True, []), torch.zeros(1)])
        for state in x:
            memory.push((state, target.clone()))
        trainer = EventTrainer(network, memory, torch.device('cpu'), batch_size=16)
        trainer.set_learning_rate(0.01)
        before = trainer.criterion(ComponentView(network)(x), target.expand(16, -1)).item()
        original_parameters = [p.detach().clone() for p in network.parameters()]
        trainer.optimize_batch(20)
        after = trainer.criterion(ComponentView(network)(x), target.expand(16, -1)).item()
        self.assertLess(after, before)
        self.assertTrue(any(not torch.equal(before_p, after_p) for before_p, after_p in zip(original_parameters, network.parameters())))
        self.assertEqual(network(x).shape, (16, 1))
        self.assertTrue(torch.isfinite(network(x)).all())

    def test_rl_replay_uses_frozen_next_components_and_terminal_event(self):
        live_robot = SimpleNamespace(visible=False, kinematics='holonomic', time_step=0.25, v_pref=1)
        robot = FullState(0, 0, 0, 0, 0.3, 2, 0, 1, 0)
        humans = [FullState(4 + i, 3, 0, 0, 0.3, 8, 8, 1, 0) for i in range(5)]
        env = SimpleNamespace(robot=live_robot, states=[[robot, humans], [robot, humans]],
                              success_reward=1, collision_penalty=-0.25)
        memory = ReplayMemory(10)
        explorer = EventExplorer(env, live_robot, torch.device('cpu'), memory=memory, gamma=0.9)
        network = model()
        explorer.update_target_model(network)
        x = states(batch=2)
        rewards = [-0.012, 1.0]
        expected = rewards[0] + 0.9 ** 0.25 * explorer.target_model(x[1:2]).item()
        explorer.update_memory(list(x), [ActionXY(0, 0)] * 2, rewards)
        self.assertEqual(len(memory), 2)
        self.assertFalse(memory[0][1].requires_grad)
        first_target = memory[0][1].clone()
        self.assertAlmostEqual(scalar_value(first_target[:-1], first_target[-1:]).item(), expected, places=6)
        self.assertAlmostEqual(first_target[:-1].sum().item(), 1.0, places=6)
        self.assertEqual(scalar_value(memory[1][1][:-1], memory[1][1][-1:]).item(), 1.0)
        with torch.no_grad():
            for parameter in network.parameters():
                parameter.add_(0.25)
        self.assertTrue(torch.equal(memory[0][1], first_target))
        self.assertAlmostEqual(explorer.target_model(x[1:2]).item(),
                               (expected - rewards[0]) / (0.9 ** 0.25), places=6)


if __name__ == '__main__':
    unittest.main()

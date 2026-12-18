import configparser
import unittest

import torch
from torch import nn

from crowd_sim.envs.policy.policy_factory import policy_factory
from crowd_sim.envs.utils.action import ActionXY
from crowd_sim.envs.utils.robot import Robot
from crowd_sim.envs.utils.state import FullState, JointState, ObservableState
from p4.prototypes.st2.model import RepairedST2
from p4.prototypes.st2.policy import RepairedPolicy, register_st2


def config():
    c = configparser.RawConfigParser()
    c.read_dict({'reward': {'collision_penalty': '-0.25', 'discomfort_dist': '.2',
                            'discomfort_penalty_factor': '.5'},
                 'robot': {'visible': 'false', 'v_pref': '1', 'radius': '.3',
                           'policy': 'st2_repaired', 'sensor': 'coordinates'}})
    return c


def joint():
    robot = FullState(0, 0, 0, 0, .3, 4, 0, 1, 0)
    humans = [ObservableState(2 + i, 1, -.5, 0, .3) for i in range(5)]
    return JointState(robot, humans)


class CheckedModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.calls = 0
        self.seen_train = []

    def forward(self, histories):
        self.calls += 1
        self.seen_train.append(self.training)
        return histories.new_zeros(histories.shape[0])


class RepairedPolicyTests(unittest.TestCase):
    def test_successor_histories_and_batch(self):
        p = RepairedPolicy(config())
        state = joint()
        history = p.observe(state)
        actions = [ActionXY(0, 0), ActionXY(1, 0)]
        successors = p.successor_histories(history, state, actions)
        self.assertEqual(tuple(successors.shape), (2, 3, 5, 13))
        torch.testing.assert_close(successors[0, :2], history[1:])
        self.assertAlmostEqual(successors[1, 2, 0, 6].item(), 2 - .125 - .25)
        self.assertAlmostEqual(successors[1, 2, 0, 4].item(), 1.)
        model = CheckedModel()
        _, scores = p.score(model, history, state)
        self.assertEqual(tuple(scores.shape), (81,))
        self.assertEqual(model.calls, 1)
        with self.assertRaises(ValueError):
            p.score(lambda h: torch.zeros((81, 1)), history, state)

    def test_real_model_and_factory_predict_phase(self):
        c = config()
        model = RepairedST2()
        register_st2(c, model)
        try:
            robot = Robot(c, 'robot')
            robot.set(0, 0, 4, 0, 0, 0, 0)
            p = robot.policy
            self.assertIsInstance(p, RepairedPolicy)
            self.assertTrue(p.multiagent_training)
            self.assertFalse(p.query_env)
            self.assertFalse(model.training)
            p.set_phase('train')
            self.assertTrue(model.training)
            action = robot.act(joint().human_states)
            self.assertIsInstance(action, ActionXY)
            self.assertTrue(model.training)
            self.assertEqual(len(p._history), 1)
            self.assertEqual(tuple(p.last_state.shape), (3, 5, 13))
            p.reset()
            self.assertEqual(len(p._history), 0)
            p.set_phase('val')
            self.assertFalse(model.training)
        finally:
            policy_factory.pop('st2_repaired', None)

    def test_behavior_scoring_has_no_dropout_but_preserves_training(self):
        model = CheckedModel()
        p = RepairedPolicy(config(), model=model)
        p.set_phase('train')
        p.predict(joint())
        self.assertEqual(model.seen_train, [False])
        self.assertTrue(model.training)
        p.set_epsilon(1.)
        p.predict(joint())
        self.assertEqual(model.calls, 1)
        self.assertEqual(len(p._history), 2)


if __name__ == '__main__':
    unittest.main()

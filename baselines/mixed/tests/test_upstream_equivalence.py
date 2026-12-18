import configparser
import json
from pathlib import Path
import tempfile
import unittest

import torch

from crowd_nav.policy.sarl import SARL
from crowd_sim.envs.crowd_sim import CrowdSim
from crowd_sim.envs.utils.robot import Robot
from p4.run import UPSTREAM
from p4.trace import Trace


def make_env():
    torch.manual_seed(42)
    torch.set_num_threads(1)
    policy_config = configparser.RawConfigParser()
    policy_config.read(str(UPSTREAM / 'crowd_nav/configs/policy.config'))
    policy = SARL()
    policy.configure(policy_config)
    policy.set_device(torch.device('cpu'))
    policy.set_phase('test')
    env_config = configparser.RawConfigParser()
    env_config.read(str(UPSTREAM / 'crowd_nav/configs/env.config'))
    env_config.set('env', 'time_limit', '2')
    env = CrowdSim()
    env.configure(env_config)
    robot = Robot(env_config, 'robot')
    robot.set_policy(policy)
    env.set_robot(robot)
    policy.set_env(env)
    return env


class UpstreamEquivalence(unittest.TestCase):
    def test_trace_preserves_actions_states_rewards_and_terminal(self):
        plain, observed = make_env(), make_env()
        left, right = plain.reset('test', 0), observed.reset('test', 0)
        with tempfile.TemporaryDirectory() as directory:
            trace = Trace(observed, Path(directory) / 'cases.jsonl')
            trace.begin(0, 'null')
            done = False
            while not done:
                a, b = plain.robot.act(left), observed.robot.act(right)
                self.assertEqual(a, b)
                left, r0, d0, i0 = plain.step(a)
                right, r1, d1, i1 = observed.step(b)
                trace.step(b, r1, d1, i1)
                self.assertEqual((r0, d0, type(i0)), (r1, d1, type(i1)))
                self.assertEqual(plain.robot.get_full_state().__dict__, observed.robot.get_full_state().__dict__)
                self.assertEqual([s.__dict__ for s in left], [s.__dict__ for s in right])
                self.assertEqual(plain.robot.policy.action_values, observed.robot.policy.action_values)
                done = d0
            row = trace.finish()
            self.assertEqual(row['outcome'], type(i0).__name__)
            self.assertEqual(row['steps'], len(plain.states))
            self.assertEqual(json.loads((Path(directory) / 'cases.jsonl').read_text())['outcome'], row['outcome'])


if __name__ == '__main__':
    unittest.main()

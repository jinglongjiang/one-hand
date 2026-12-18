import configparser
import unittest

import torch
from crowd_sim.envs.utils.state import JointState

from p4.evaluation import SCENES
from p4.prototypes.st2.model import RepairedST2
from p4.prototypes.st2.policy import RepairedPolicy
from p4.prototypes.st2.six_scenes import ENV_CONFIG, audited_reset, scene_env


class SixSceneEnvTest(unittest.TestCase):
    def test_scene_geometry_seed_and_variable_humans(self):
        torch.manual_seed(0)
        ini = configparser.RawConfigParser()
        ini.read(str(ENV_CONFIG))
        policy = RepairedPolicy(ini, .9, .25, RepairedST2())
        policy.set_phase('test')
        for name, rule, humans, radius, width in SCENES:
            scene = dict(name=name, rule=rule, humans=humans, circle_radius=radius, square_width=width)
            env = scene_env(scene, policy)
            observation, seed, initial, _ = audited_reset(env, 'test', 3)
            self.assertEqual(seed, 1003)
            self.assertEqual(len(observation), humans)
            self.assertEqual((initial['robot']['py'], initial['robot']['gy']), (-radius, radius))
            self.assertFalse(env.robot.visible)
            if rule == 'circle_crossing':  # humans start on the scene's circle (noise <= 0.5 m)
                for h in initial['humans']:
                    self.assertLess(abs((h['px'] ** 2 + h['py'] ** 2) ** .5 - radius), 1.)
            else:
                self.assertTrue(all(abs(h['py']) <= width / 2 for h in initial['humans']))
            policy.reset()
            joint = JointState(env.robot.get_full_state(), observation)
            action = policy.predict(joint)
            self.assertIn(action, policy.candidates(joint))
            with self.assertRaises(AssertionError):
                env.onestep_lookahead(action)
            _, again, _, _ = audited_reset(env, 'val', 100)
            self.assertEqual(again, 100)


if __name__ == '__main__':
    unittest.main()

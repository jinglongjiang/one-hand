from .agent import Agent

from crowd_sim.policy import policy_factory
from crowd_sim.common.types import JointState


class Human(Agent):
    def __init__(self, config):
        super().__init__(config)
        self.policy = policy_factory[config["policy"]["name"]]()
        self.policy.configure(config)

    def act(self, ob):
        """Act according to other agents observable states"""
        state = JointState(self.get_full_state(), ob)
        action = self.policy.predict(state)
        return action

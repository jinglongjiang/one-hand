"""Observable-state action candidates and local ST² lookahead rewards."""

import math

import torch

from crowd_nav.policy.cadrl import CADRL
from crowd_sim.envs.policy.policy import Policy
from crowd_sim.envs.utils.action import ActionXY
from crowd_sim.envs.utils.state import FullState, ObservableState


class RepairedPolicy(Policy):
    def __init__(self, reward_config, gamma=0.9, time_step=0.25, model=None):
        super().__init__()
        self.kinematics = 'holonomic'
        self.trainable = True
        self.multiagent_training = True
        self.query_env = False
        self.device = torch.device('cpu')
        self.epsilon = 0.0
        self.gamma = gamma
        self.time_step = time_step
        self.collision_penalty = reward_config.getfloat('reward', 'collision_penalty')
        self.discomfort_dist = reward_config.getfloat('reward', 'discomfort_dist')
        self.discomfort_penalty_factor = reward_config.getfloat('reward', 'discomfort_penalty_factor')
        self._action_policy = CADRL()
        self._action_policy.kinematics = 'holonomic'
        self._action_policy.speed_samples = 5
        self._action_policy.rotation_samples = 16
        self._action_speed = None
        self.reset()
        self.set_model(model)
        self.set_phase('test')

    def set_model(self, model):
        self.model = model
        if model is not None:
            model.to(self.device)
            model.train(self.phase == 'train')

    def set_phase(self, phase):
        if phase not in ('train', 'val', 'test'):
            raise ValueError('phase must be train, val or test')
        self.phase = phase
        if self.model is not None:
            self.model.train(phase == 'train')

    def set_device(self, device):
        self.device = torch.device(device)
        if self.model is not None:
            self.model.to(self.device)

    def set_epsilon(self, epsilon):
        if not 0 <= epsilon <= 1:
            raise ValueError('epsilon must be between zero and one')
        self.epsilon = epsilon

    def reset(self):
        self._history = []
        self.last_state = None

    def observe(self, joint_state):
        """Call exactly once per real environment step, including after reset."""
        if joint_state.human_states:
            pairs = torch.tensor([joint_state.self_state + human for human in joint_state.human_states],
                                 dtype=torch.float32)
            frame = self._action_policy.rotate(pairs)
        else:
            frame = torch.empty((0, 13), dtype=torch.float32)
        self._history.append(frame)
        self._history = self._history[-3:]
        frames = [self._history[0]] * (3 - len(self._history)) + self._history
        return torch.stack(frames)

    def candidates(self, joint_state):
        speed = joint_state.self_state.v_pref
        if self._action_speed != speed:
            self._action_policy.build_action_space(speed)
            self._action_speed = speed
        return self._action_policy.action_space

    def _predict_humans(self, joint_state):
        return [ObservableState(h.px + h.vx * self.time_step, h.py + h.vy * self.time_step,
                                h.vx, h.vy, h.radius) for h in joint_state.human_states]

    def successors(self, joint_state, actions):
        robot = joint_state.self_state
        angle = math.atan2(robot.gy - robot.py, robot.gx - robot.px)
        c, s = math.cos(angle), math.sin(angle)
        humans = self._predict_humans(joint_state)
        queries, rewards = [], []
        for action in actions:
            x = robot.px + action.vx * self.time_step
            y = robot.py + action.vy * self.time_step
            dg = math.hypot(robot.gx - x, robot.gy - y)
            queries.append([dg, robot.v_pref, 0., robot.radius,
                            action.vx * c + action.vy * s,
                            action.vy * c - action.vx * s])
            clearance = min((math.hypot(x - h.px, y - h.py)
                             - robot.radius - h.radius for h in humans),
                            default=float('inf'))
            if clearance < 0:
                reward = self.collision_penalty
            elif dg < robot.radius:
                reward = 1.0
            elif clearance < self.discomfort_dist:
                reward = (clearance - self.discomfort_dist) * self.discomfort_penalty_factor * self.time_step
            else:
                reward = 0.0
            rewards.append(reward)
        return (torch.tensor(queries, dtype=torch.float32).reshape(-1, 6),
                torch.tensor(rewards, dtype=torch.float32))

    def successor_histories(self, history, joint_state, actions):
        robot = joint_state.self_state
        humans = self._predict_humans(joint_state)
        pairs = []
        for action in actions:
            successor = FullState(robot.px + action.vx * self.time_step,
                                  robot.py + action.vy * self.time_step,
                                  action.vx, action.vy, robot.radius,
                                  robot.gx, robot.gy, robot.v_pref, robot.theta)
            pairs.extend(successor + human for human in humans)
        n = len(humans)
        if n < 1:
            raise ValueError('at least one observable human is required')
        pairs = history.new_tensor(pairs)
        frames = self._action_policy.rotate(pairs).reshape(len(actions), 1, n, 13)
        observed = history[None, 1:].expand(len(actions), -1, -1, -1)
        return torch.cat((observed, frames), dim=1)

    def score(self, model, history, joint_state):
        actions = self.candidates(joint_state)
        _, rewards = self.successors(joint_state, actions)
        histories = self.successor_histories(history, joint_state, actions)
        values = model(histories)
        if values.shape != (len(actions),):
            raise ValueError('model must return shape [number of candidate actions]')
        rewards = rewards.to(device=history.device, dtype=history.dtype)
        return actions, rewards + self.gamma ** (self.time_step * joint_state.self_state.v_pref) * values

    def predict(self, joint_state):
        if self.model is None:
            raise ValueError('a value model must be set before predict')
        self.last_state = self.observe(joint_state).to(self.device)
        if self.reach_destination(joint_state):
            return ActionXY(0, 0)
        actions = self.candidates(joint_state)
        if self.phase == 'train' and torch.rand(()).item() < self.epsilon:
            return actions[torch.randint(len(actions), ()).item()]
        was_training = self.model.training
        self.model.eval()
        try:
            with torch.no_grad():
                actions, scores = self.score(self.model, self.last_state, joint_state)
        finally:
            self.model.train(was_training)
        return actions[scores.argmax().item()]


def register_st2(reward_config, model, gamma=0.9, time_step=0.25):
    """Register an initialized test-mode policy for CrowdNav's Robot factory."""
    from crowd_sim.envs.policy.policy_factory import policy_factory
    policy_factory['st2_repaired'] = lambda: RepairedPolicy(reward_config, gamma, time_step, model)

import math

import torch
from torch import nn
from torch.nn import functional as F

from crowd_nav.utils.explorer import Explorer
from crowd_nav.utils.trainer import Trainer
from crowd_sim.envs.utils.utils import point_to_segment_dist
from p4.prototypes.event_critic.model import ComponentView


def terminal_event(human_count, success, contacts, device=None, dtype=torch.float32):
    probabilities = torch.zeros(human_count + 2, device=device, dtype=dtype)
    if success:
        if contacts:
            raise ValueError('Terminal outcome must use the upstream collision-before-goal priority')
        probabilities[0] = 1
    else:
        if not contacts or len(set(contacts)) != len(contacts) or any(i < 0 or i >= human_count for i in contacts):
            raise ValueError('A collision needs a nonempty unique set of swept contacts')
        probabilities[torch.tensor(contacts, device=device, dtype=torch.long) + 1] = 1.0 / len(contacts)
    return probabilities


def continuation(probabilities, discomfort, reward, gamma_bar):
    if not 0 <= gamma_bar <= 1:
        raise ValueError('Invalid discount')
    target = gamma_bar * probabilities
    target = target.clone()
    target[..., -1] += 1 - gamma_bar
    return target, reward + gamma_bar * discomfort


def monte_carlo_components(rewards, final_event, gamma_bar):
    """Final reward is represented by its absorbing event, never counted twice."""
    probabilities = final_event
    discomfort = final_event.new_zeros(1)
    values = [torch.cat([probabilities, discomfort])]
    for reward in reversed(rewards[:-1]):
        probabilities, discomfort = continuation(probabilities, discomfort, reward, gamma_bar)
        values.append(torch.cat([probabilities, discomfort]))
    return list(reversed(values))


def swept_contacts(robot, humans, action, dt):
    if not hasattr(action, 'vx'):
        raise ValueError('This prototype is frozen to the mother holonomic action space')
    contacts = []
    for i, human in enumerate(humans):
        px, py = human.px - robot.px, human.py - robot.py
        ex = px + (human.vx - action.vx) * dt
        ey = py + (human.vy - action.vy) * dt
        clearance = point_to_segment_dist(px, py, ex, ey, 0, 0) - human.radius - robot.radius
        if clearance < 0:
            contacts.append(i)
    return contacts


class EventLoss(nn.Module):
    def __init__(self, discomfort_weight=1.0):
        super().__init__()
        self.discomfort_weight = discomfort_weight

    def forward(self, outputs, targets):
        if outputs.shape != targets.shape:
            raise ValueError('Event output/target shape mismatch')
        if not torch.isfinite(outputs).all():
            raise ValueError('Nonfinite event prediction')
        probabilities = targets[:, :-1]
        if not torch.isfinite(targets).all() or torch.any(probabilities < 0):
            raise ValueError('Invalid event target')
        if not torch.allclose(probabilities.sum(-1), torch.ones_like(probabilities[:, 0]), atol=1e-5):
            raise ValueError('Event target mass is not conserved')
        if torch.any(targets[:, -1] > 1e-6):
            raise ValueError('Discomfort component must not contain goal reward')
        return (F.kl_div(outputs[:, :-1], probabilities, reduction='batchmean') +
                self.discomfort_weight * F.mse_loss(outputs[:, -1:], targets[:, -1:]))


class EventTrainer(Trainer):
    def __init__(self, model, memory, device, batch_size, discomfort_weight=1.0):
        super().__init__(ComponentView(model), memory, device, batch_size)
        self.criterion = EventLoss(discomfort_weight).to(device)


class EventExplorer(Explorer):
    def update_memory(self, states, actions, rewards, imitation_learning=False):
        if self.memory is None or self.gamma is None:
            raise ValueError('Memory or gamma is not set')
        if len(self.env.states) != len(states) or not states:
            raise ValueError('Raw upstream trajectory and replay states differ')
        if self.env.robot.visible or self.env.robot.kinematics != 'holonomic':
            raise ValueError('Event critic protocol requires an invisible holonomic robot')
        if self.env.success_reward != 1 or self.env.collision_penalty != -0.25:
            raise ValueError('Event composition must match the frozen upstream reward')
        robot, humans = self.env.states[-1]
        if rewards[-1] == self.env.collision_penalty:
            contacts = swept_contacts(robot, humans, actions[-1], self.robot.time_step)
            event = terminal_event(len(humans), False, contacts, device=self.device)
        elif rewards[-1] == self.env.success_reward:
            event = terminal_event(len(humans), True, [], device=self.device)
        else:
            raise ValueError('Only completed success/collision episodes enter replay, as upstream')
        gamma_bar = math.pow(self.gamma, self.robot.time_step * self.robot.v_pref)
        if imitation_learning:
            targets = monte_carlo_components(rewards, event, gamma_bar)
        else:
            targets = []
            with torch.no_grad():
                for i in range(len(states)):
                    if i == len(states) - 1:
                        probabilities, discomfort = event, event.new_zeros(1)
                    else:
                        log_probabilities, discomfort = self.target_model.log_components(states[i + 1].unsqueeze(0))
                        probabilities, discomfort = continuation(log_probabilities.exp().squeeze(0), discomfort.squeeze(0),
                                                                 rewards[i], gamma_bar)
                    targets.append(torch.cat([probabilities, discomfort]))
        for state, target in zip(states, targets):
            if imitation_learning:
                state = self.target_policy.transform(state)
            self.memory.push((state, target.detach()))

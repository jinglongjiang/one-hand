import logging

import torch
from torch import nn
from torch.nn import functional as F

from crowd_nav.policy.cadrl import mlp
from crowd_nav.policy.sarl import SARL, ValueNetwork


def scalar_value(probabilities, discomfort):
    """The frozen upstream reward is +1 goal, -0.25 collision, plus discomfort."""
    return probabilities[..., :1] - 0.25 * probabilities[..., 1:-1].sum(-1, keepdim=True) + discomfort


class EventValueNetwork(ValueNetwork):
    def __init__(self, input_dim, self_state_dim, mlp1_dims, mlp2_dims, mlp3_dims,
                 attention_dims, with_global_state, cell_size, cell_num):
        super().__init__(input_dim, self_state_dim, mlp1_dims, mlp2_dims,
                         mlp3_dims[:-1] + [3], attention_dims, with_global_state, cell_size, cell_num)
        self.cause = mlp(2 * mlp2_dims[-1] + self_state_dim, [100, 1])

    def log_components(self, state):
        size = state.shape
        self_state = state[:, 0, :self.self_state_dim]
        mlp1_output = self.mlp1(state.reshape(-1, size[2]))
        features = self.mlp2(mlp1_output).reshape(size[0], size[1], -1)
        if self.with_global_state:
            global_state = mlp1_output.reshape(size[0], size[1], -1).mean(1, keepdim=True)
            global_state = global_state.expand(size[0], size[1], self.global_state_dim).reshape(-1, self.global_state_dim)
            attention_input = torch.cat([mlp1_output, global_state], 1)
        else:
            attention_input = mlp1_output
        scores = self.attention(attention_input).reshape(size[0], size[1])
        # Preserve upstream attention, including its zero-score mask.
        scores_exp = torch.exp(scores) * (scores != 0).float()
        weights = scores_exp / scores_exp.sum(1, keepdim=True)
        self.attention_weights = weights[0].detach().cpu().numpy()
        pooled = (weights.unsqueeze(-1) * features).sum(1)
        joint = torch.cat([self_state, pooled], 1)
        global_logits = self.mlp3(joint)
        cause_input = torch.cat([features, joint.unsqueeze(1).expand(-1, size[1], -1)], -1)
        cause_logits = self.cause(cause_input).squeeze(-1)
        event_logits = torch.cat([global_logits[:, :1], cause_logits, global_logits[:, 1:2]], 1)
        return F.log_softmax(event_logits, dim=1), -F.softplus(global_logits[:, 2:3])

    def forward(self, state):
        log_probabilities, discomfort = self.log_components(state)
        return scalar_value(log_probabilities.exp(), discomfort)


class EventSARL(SARL):
    def configure(self, config):
        self.set_common_parameters(config)
        dimensions = {name: [int(x) for x in config.get('sarl', name).split(', ')]
                      for name in ('mlp1_dims', 'mlp2_dims', 'mlp3_dims', 'attention_dims')}
        self.with_om = config.getboolean('sarl', 'with_om')
        if self.with_om:
            raise ValueError('Event critic protocol uses the upstream SARL without occupancy maps')
        self.model = EventValueNetwork(self.input_dim(), self.self_state_dim, **dimensions,
                                      with_global_state=config.getboolean('sarl', 'with_global_state'),
                                      cell_size=self.cell_size, cell_num=self.cell_num)
        self.multiagent_training = config.getboolean('sarl', 'multiagent_training')
        logging.info('Policy: SARL with set-valued absorbing-event critic; unchanged action selection')


class ComponentView(nn.Module):
    """Expose event outputs only to the existing Trainer; policy still receives V."""
    def __init__(self, value_model):
        super().__init__()
        self.value_model = value_model

    def forward(self, state):
        log_probabilities, discomfort = self.value_model.log_components(state)
        return torch.cat([log_probabilities, discomfort], 1)

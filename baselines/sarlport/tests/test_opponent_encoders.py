import numpy as np
import torch
from gymnasium.spaces import Box
from p4.prototypes.kinematic_handoff.opponents import SARLEncoder, SARLGMaxEncoder, DSRNNEncoder


def test_temporal_and_empty_people():
    torch.manual_seed(3)
    kwargs = dict(observation_space=Box(-np.inf, np.inf, shape=(132,), dtype=np.float32),
                  embed_dim=128, robot_state_dims=8, human_state_dims=5, max_human_num=5,
                  n_past=4, num_heads=2, features_dim=128, handle_pad_obs=False)
    data = torch.randn(3, 4, 33)
    sarl, dsrnn = SARLEncoder(**kwargs), DSRNNEncoder(**kwargs)
    changed = data.clone(); changed[:, 0, 8] += 10
    assert torch.equal(sarl(data.flatten(1)), sarl(changed.flatten(1)))
    assert not torch.allclose(dsrnn(data.flatten(1)), dsrnn(changed.flatten(1)))
    data[:, :, 8:].reshape(3, 4, 5, 5)[:, :, :, :2] = -1000
    assert torch.isfinite(sarl(data.flatten(1))).all()
    assert torch.isfinite(dsrnn(data.flatten(1))).all()


def test_sarl_gmax_parameters_gradients_and_duplication():
    torch.manual_seed(18)
    kwargs = dict(observation_space=Box(-np.inf, np.inf, shape=(132,), dtype=np.float32),
                  embed_dim=128, robot_state_dims=8, human_state_dims=5, max_human_num=5,
                  n_past=4, num_heads=2, features_dim=128, handle_pad_obs=False)
    baseline, model = SARLEncoder(**kwargs), SARLGMaxEncoder(**kwargs)
    assert sum(p.numel() for p in baseline.parameters()) == sum(p.numel() for p in model.parameters())
    joint = torch.randn(32, 4, 5, 10)
    model.encode(joint).sum().backward()
    assert all(p.grad is not None and torch.count_nonzero(p.grad) > 0 for p in model.parameters())
    assert all(p.grad is not None and torch.count_nonzero(p.grad) > 0 for p in model.score.parameters())
    assert torch.allclose(model.encode(joint), model.encode(joint.repeat(1, 1, 4, 1)), atol=1e-6, rtol=1e-6)
    pair = torch.randn(2, 5, 400)
    assert torch.equal(model.pool(pair, torch.randn(2, 5), torch.zeros(2, 5, dtype=torch.bool)), torch.zeros(2, 400))

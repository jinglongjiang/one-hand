import numpy as np
import torch

from crowd_nav.algorithms.kinematicrl.gated_transformer import SpatialTemporalEncoder


def test_rotation_and_zero_velocity():
    robot = torch.tensor([[0., 0., 0.2, 0.5, 0.1, 2., 1., 0.3]])
    humans = torch.tensor([[[1., 2., 0., 0., 0.3], [-1., 2., 0.3, 0.4, 0.3]]])
    angle = 0.7
    rotation = torch.tensor([[np.cos(angle), -np.sin(angle)],
                             [np.sin(angle), np.cos(angle)]], dtype=torch.float32)
    rr, hh = robot.clone(), humans.clone()
    for x in (rr[..., :2], rr[..., 5:7], hh[..., :2], hh[..., 2:4]):
        x[...] = x @ rotation.T
    rr[..., 2] += angle
    before = SpatialTemporalEncoder.transform_to_polar(robot, humans)
    after = SpatialTemporalEncoder.transform_to_polar(rr, hh)
    for a, b in zip(before, after):
        torch.testing.assert_close(a, b, atol=1e-6, rtol=0)
    assert before[0][..., 4].item() == 0
    assert before[1][0, 0, 3].item() == 0
    assert before[1][0, 1, 3].item() != 0

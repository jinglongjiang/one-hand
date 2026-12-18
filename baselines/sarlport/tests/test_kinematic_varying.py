import torch
from torch import nn

from p4.prototypes.kinematic_handoff.varying import encode_varying, original_polar


class Block(nn.Module):
    def __init__(self):
        super().__init__()
        self.attention = nn.MultiheadAttention(8, 2, batch_first=True)

    def forward(self, x, key_padding_mask=None, attn_mask=None):
        return self.attention(x, x, x, key_padding_mask=key_padding_mask, attn_mask=attn_mask)[0]


class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.n_past = 4
        self.embedding = nn.Linear(10, 8)
        self.spatial_encoder = Block()
        self.temporal_encoder = Block()
        self.positional_encoding = nn.Identity()
        self.output_layer = nn.Linear(13, 6)

    def transform_to_polar(self, robot, human):
        r = robot.new_zeros((*robot.shape[:-1], 5))
        h = human.clone()
        return r, h


def test_padding_is_ignored_and_empty_frames_are_finite():
    torch.manual_seed(7)
    model = Encoder().eval()
    frame = torch.zeros(4, 8 + 6 * 5)
    frame[:, :8] = torch.tensor([0., 0., 0.7, 0., 0., 1., 1., 0.3])
    frame[:, 8:13] = torch.tensor([1., 2., 0., 0., 0.3])
    frame[:, -5] = 1
    original = encode_varying(model, frame.reshape(1, -1), 5)
    changed = frame.clone()
    changed[:, 13:33] = 100
    torch.testing.assert_close(original, encode_varying(model, changed.reshape(1, -1), 5))
    empty = frame.clone()
    empty[:, -5:] = 0
    assert torch.isfinite(encode_varying(model, empty.reshape(1, -1), 5)).all()
    _, human = original_polar(model, frame[0, :8], frame[0, 8:33].reshape(5, 5))
    torch.testing.assert_close(human[0, 3], torch.tensor(-0.7))


def test_matches_original_encoder_for_five_people():
    from gymnasium.spaces import Box
    from types import SimpleNamespace
    from crowd_nav.algorithms.kinematicrl.gated_transformer import SpatialTemporalEncoder

    torch.manual_seed(42)
    model = SpatialTemporalEncoder(Box(-float('inf'), float('inf'), (132,)),
                                   embed_dim=16, robot_state_dims=8, human_state_dims=5,
                                   max_human_num=5, n_past=4, num_heads=2,
                                   features_dim=32, handle_pad_obs=False).eval()
    native_transform = SimpleNamespace(transform_to_polar=model.transform_to_polar)
    model.transform_to_polar = lambda r, h: original_polar(native_transform, r, h)
    assert model.transform_to_polar(torch.tensor([[0., 0., 0.7, 0., 0., 1., 1., 0.3]]),
                                    torch.tensor([[[1., 2., 0., 0., 0.3]]]))[0][0, 4] != 0
    fixed = torch.randn(2, 4, 33)
    expanded = torch.zeros(2, 4, 8 + 20 * 6)
    expanded[..., :33] = fixed
    expanded[..., -20:-15] = 1
    with torch.no_grad():
        expected = model.forward_fixed_human(fixed.reshape(2, -1))
        actual = encode_varying(model, expanded.reshape(2, -1), 20)
    torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-5)

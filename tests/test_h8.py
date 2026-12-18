import pytest
import torch
from p4.prototypes.kinematic_handoff.pooling import BearingPolicy, GapPolicy, TimeFirstMaxPolicy
from p4.prototypes.kinematic_handoff.varying import encode_varying
from test_kinematic_pooling import build, frames


@pytest.mark.parametrize("cls,name", [(BearingPolicy, "bearing"), (GapPolicy, "gap")])
def test_architecture(cls, name):
    base = build(TimeFirstMaxPolicy).eval().features_extractor
    enc = build(cls).eval().features_extractor
    weight = getattr(enc, name)
    assert not weight.count_nonzero()
    for key, x in base.state_dict().items():
        assert torch.equal(x, enc.state_dict()[key])
    fixed, padded = frames()
    y = enc(fixed)
    torch.testing.assert_close(y, base(fixed), atol=0, rtol=0)
    y.square().sum().backward()
    assert torch.isfinite(weight.grad).all() and weight.grad.count_nonzero()
    with torch.no_grad():
        weight.copy_(weight.grad.sign() * .2)
        assert not torch.equal(y, enc(fixed))
        torch.testing.assert_close(enc(fixed), encode_varying(enc, padded.flatten(1), 20), atol=1e-5, rtol=1e-5)
        padded[0, :, -20:] = 0
        padded[1, -1, -20:] = 0
        padded[2, :2, -20:] = 0
        before = encode_varying(enc, padded.flatten(1), 20)
        padded[..., 33:108] *= -3
        assert torch.isfinite(before).all()
        torch.testing.assert_close(before, encode_varying(enc, padded.flatten(1), 20), atol=0, rtol=0)


def test_gap_geometry_and_padding():
    enc = build(GapPolicy).eval().features_extractor
    with torch.no_grad():
        enc.gap.copy_(torch.eye(2))
    current = torch.tensor([[[1.,0.,1.,0.,.6], [2.,0.,0.,0.,.6], [1.,0.,1.,0.,.6], [0.,0.,0.,0.,0.]]])
    bias = enc.gap_bias(current, torch.tensor([[True,True,True,False]]))
    assert bias[:, :, -1].isneginf().all() and bias[:, :, :3].isfinite().all()
    assert bias[:, :3, :3].diagonal(dim1=-2, dim2=-1).eq(0).all()
    torch.testing.assert_close(bias[:, 0, 1], torch.tensor([-.2, -1.]).tanh())
    assert bias[1, 0, 2] == 0

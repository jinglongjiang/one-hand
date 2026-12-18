import unittest

import torch

from p4.prototypes.st2.model import FixedAttention, RepairedST2
from third_party.ST2.crowd_nav.policy.ST2 import Encoder, Embedding


class TestRepairedST2(unittest.TestCase):
    def test_attention_uses_keys_with_dynamic_heads(self):
        torch.manual_seed(2)
        layer = FixedAttention(embed_dim=12, num_heads=3, dropout=0, attention_dropout=0).eval()
        x = torch.randn(2, 4, 12)
        q, k, v = map(layer.transpose_multihead, layer.qkv(x).chunk(3, -1))
        weights = torch.softmax((q @ k.transpose(-2, -1)) * layer.scales, -1)
        expected = layer.out((weights @ v).transpose(1, 2).reshape(2, 4, 12))
        torch.testing.assert_close(layer(x), expected)
        self.assertFalse(torch.allclose(weights, torch.full_like(weights, 0.25)))

    def test_padding_and_gradients(self):
        torch.manual_seed(3)
        model = RepairedST2().eval()
        history = torch.randn(2, 3, 2, 13)
        history[:, :, :, :6] = history[:, :, :1, :6]
        padded = torch.full((2, 3, 4, 13), float('nan'))
        padded[0, :, 1:3] = history[0]
        padded[1, :, 2:4] = history[1]
        padded[1, :, 0] = 1e30
        padded.requires_grad_()
        mask = torch.tensor([[False, True, True, False], [False, False, True, True]])
        expected = model(history)
        actual = model(padded, mask)
        torch.testing.assert_close(actual, expected)
        actual.sum().backward()
        self.assertTrue(torch.isfinite(padded.grad).all())
        self.assertEqual(padded.grad.masked_select(~mask[:, None, :, None].expand_as(padded)).abs().sum().item(), 0.)
        self.assertGreater(padded.grad.masked_select(mask[:, None, :, None].expand_as(padded)).abs().sum().item(), 0.)
        self.assertIsInstance(model.embedding, Embedding)
        self.assertIsInstance(model.spatial_encoder, Encoder)
        self.assertIsInstance(model.temporal_encoder, Encoder)

    def test_shapes_and_invalid_masks(self):
        model = RepairedST2().eval()
        for n in (1, 5, 9):
            x = torch.randn(2, 3, n, 13)
            self.assertEqual(model(x).shape, (2,))
            self.assertEqual(model.encode_history(x).shape, (2, 3 * n, 128))
            with self.assertRaises(ValueError):
                model(x, torch.zeros(2, n, dtype=torch.bool))
            with self.assertRaises(ValueError):
                model(x, torch.ones(2, n))
        with self.assertRaises(ValueError):
            model(torch.randn(2, 2, 5, 13))

import math
import torch as th
import torch.nn as nn


class SinusoidalPositionalEncoding(nn.Module):
    def __init__(self, features: int, max_seq_len: int = 128):
        """
        Sinusoidal positional encoding module.

        :param features: Number of feature dimensions for input tensor, should equal embed dimension
        :param max_seq_len: Maximum sequence length supported by the encoding.
        """
        super(SinusoidalPositionalEncoding, self).__init__()
        self.features = features
        self.max_seq_len = max_seq_len

        pe = th.zeros(max_seq_len, features)
        position = th.arange(0, max_seq_len, dtype=th.float).unsqueeze(1)
        div_term = th.exp(th.arange(0, features, 2).float() * (-math.log(10000.0) / features))

        pe[:, 0::2] = th.sin(position * div_term)
        pe[:, 1::2] = th.cos(position * div_term)
        pe = pe.unsqueeze(0)  # Shape: (1, max_seq_len, features)
        # Register positional encoding as a buffer to avoid gradient updates
        self.register_buffer("positional_encoding", pe)

    def forward(self, x: th.Tensor) -> th.Tensor:
        """
        Add sinusoidal positional encoding to the input tensor.

        :param x: Input tensor of shape (batch, seq_len, features).
        :return: Tensor with positional encoding added, of shape (batch, seq_len, features).
        """
        seq_len = x.size(1)
        return x + self.positional_encoding[:, :seq_len, :]

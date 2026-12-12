import torch as th
import torch.nn as nn
from typing import Optional


class UnbiasedResidualGatingBlock(nn.Module):
    def __init__(
        self,
        embed_dim,
        num_heads,
        dropout=0.2,
        dim_feedforward=512,
    ):
        super().__init__()
        self.attention_layer_norm = nn.LayerNorm(embed_dim)
        self.attention = nn.MultiheadAttention(embed_dim, num_heads, dropout=dropout, batch_first=True)
        self.attention_dropout = nn.Dropout(dropout)

        # ! set bias to False to avoid adding to padded entries
        self.gate1_gru = nn.GRUCell(embed_dim, embed_dim, bias=False)

        self.mlp_layer_norm = nn.LayerNorm(embed_dim)
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, dim_feedforward),
            nn.ReLU(),
            nn.Linear(dim_feedforward, embed_dim),
        )
        self.mlp_dropout = nn.Dropout(dropout)

        # GRU-based gating for MLP
        self.gate2_gru = nn.GRUCell(embed_dim, embed_dim, bias=False)

    def forward(self, x, key_padding_mask: Optional[th.Tensor] = None, attn_mask: Optional[th.Tensor] = None):
        """
        :param key_padding_mask: boolean or binary mask of shape (batch, seq_len),
            where `True` value indicates the corresponding entry is padding
        """
        residual = x
        x = self.attention_layer_norm(x)
        attn_out, _ = self.attention(x, x, x, key_padding_mask=key_padding_mask, attn_mask=attn_mask)
        attn_out = self.attention_dropout(attn_out)
        # Compute gating using GRU
        gate1_input = attn_out.contiguous().view(-1, attn_out.size(-1))
        residual_flat = residual.view(-1, residual.size(-1))
        gated_attn = self.gate1_gru(gate1_input, residual_flat)
        x = gated_attn.view(residual.shape)

        residual = x
        x = self.mlp_layer_norm(x)
        mlp_out = self.mlp(x)
        mlp_out = self.mlp_dropout(mlp_out)
        gate2_input = mlp_out.view(-1, mlp_out.size(-1))
        gated_mlp = self.gate2_gru(gate2_input, residual_flat)
        x = gated_mlp.view(residual.shape)

        return x

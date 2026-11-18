"""Causal Multi-Head Self-Attention in pure PyTorch (Rule 3)."""

import math
import torch
import torch.nn as nn


class CausalSelfAttention(nn.Module):
    """Causal Multi-Head Self-Attention with scaled dot-product attention."""

    def __init__(self, d_model: int = 512, n_heads: int = 8, max_seq_len: int = 512, dropout: float = 0.1):
        super().__init__()
        assert d_model % n_heads == 0, "d_model must be divisible by n_heads"

        self.d_model = d_model
        self.n_heads = n_heads
        self.d_k = d_model // n_heads

        # Projections in basic PyTorch Linear layers
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)

        self.dropout = nn.Dropout(dropout)

        # Causal mask buffer: lower triangular
        mask = torch.tril(torch.ones(max_seq_len, max_seq_len)).view(1, 1, max_seq_len, max_seq_len)
        self.register_buffer("causal_mask", mask)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch_size, seq_len, d_model)
        b, s, d = x.shape

        q = self.q_proj(x).view(b, s, self.n_heads, self.d_k).transpose(1, 2)  # (b, h, s, d_k)
        k = self.k_proj(x).view(b, s, self.n_heads, self.d_k).transpose(1, 2)  # (b, h, s, d_k)
        v = self.v_proj(x).view(b, s, self.n_heads, self.d_k).transpose(1, 2)  # (b, h, s, d_k)

        # Scaled dot-product
        scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.d_k)

        # Apply causal mask
        mask = self.causal_mask[:, :, :s, :s]
        scores = scores.masked_fill(mask == 0, float("-inf"))

        attn_weights = torch.softmax(scores, dim=-1)
        attn_weights = self.dropout(attn_weights)

        context = torch.matmul(attn_weights, v)  # (b, h, s, d_k)
        context = context.transpose(1, 2).contiguous().view(b, s, d)

        return self.out_proj(context)

"""Causal Multi-Head Self-Attention with Rotary Position Embeddings (RoPE) and Dual Execution Paths.

Rule 3 Compliance:
- Pure PyTorch implementation (torch.nn.Module, basic tensor operations).
- Dual attention modes: 'manual' (explicit lower-triangular causal mask) and 'fused' (F.scaled_dot_product_attention).
- Rotary Position Embeddings (RoPE) for relative sequence position representation.
- Optional Key-Value (KV) cache for fast autoregressive generation.
"""

import math
from typing import Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F


def precompute_rope_freqs(dim: int, max_seq_len: int = 512, theta: float = 10000.0) -> Tuple[torch.Tensor, torch.Tensor]:
    """Precompute cosine and sine frequency tensors for Rotary Position Embeddings (RoPE)."""
    assert dim % 2 == 0, "Dimension for RoPE must be even"
    # Frequencies: 1.0 / (theta ** (2i / dim)) for i in [0, dim/2)
    freqs = 1.0 / (theta ** (torch.arange(0, dim, 2).float() / dim))
    t = torch.arange(max_seq_len).float()
    angles = torch.outer(t, freqs)  # (max_seq_len, dim/2)

    # Repeat along the last dimension to match full head_dim
    cos = torch.cos(angles).repeat_interleave(2, dim=-1)  # (max_seq_len, dim)
    sin = torch.sin(angles).repeat_interleave(2, dim=-1)  # (max_seq_len, dim)
    return cos, sin


def rotate_half(x: torch.Tensor) -> torch.Tensor:
    """Rotates half the hidden dimensions of the input tensor."""
    x1 = x[..., 0::2]
    x2 = x[..., 1::2]
    return torch.stack((-x2, x1), dim=-1).flatten(-2)


def apply_rotary_emb(
    q: torch.Tensor,
    k: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    offset: int = 0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Apply Rotary Position Embeddings (RoPE) to query and key tensors."""
    seq_len = q.shape[2]
    cos_slice = cos[offset : offset + seq_len, :].unsqueeze(0).unsqueeze(0)  # (1, 1, seq_len, dim)
    sin_slice = sin[offset : offset + seq_len, :].unsqueeze(0).unsqueeze(0)

    q_embed = (q * cos_slice) + (rotate_half(q) * sin_slice)
    k_embed = (k * cos_slice) + (rotate_half(k) * sin_slice)
    return q_embed, k_embed


class CausalSelfAttention(nn.Module):
    """Causal Multi-Head Self-Attention with RoPE and Dual Attention Paths (Manual & Fused)."""

    def __init__(
        self,
        d_model: int = 512,
        n_heads: int = 8,
        max_seq_len: int = 512,
        dropout: float = 0.1,
        use_rope: bool = True,
        rope_base: float = 10000.0,
        attn_mode: str = "fused",
    ):
        super().__init__()
        assert d_model % n_heads == 0, f"d_model ({d_model}) must be divisible by n_heads ({n_heads})"

        self.d_model = d_model
        self.n_heads = n_heads
        self.d_k = d_model // n_heads
        self.max_seq_len = max_seq_len
        self.use_rope = use_rope
        self.attn_mode = attn_mode

        # Linear projections
        self.q_proj = nn.Linear(d_model, d_model, bias=False)
        self.k_proj = nn.Linear(d_model, d_model, bias=False)
        self.v_proj = nn.Linear(d_model, d_model, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)

        self.dropout = nn.Dropout(dropout)

        # Causal mask buffer: lower triangular matrix (1 where attention is allowed, 0 where masked)
        mask = torch.tril(torch.ones(max_seq_len, max_seq_len)).view(1, 1, max_seq_len, max_seq_len)
        self.register_buffer("causal_mask", mask, persistent=False)

        # Precomputed RoPE frequencies
        if use_rope:
            cos, sin = precompute_rope_freqs(self.d_k, max_seq_len=max_seq_len, theta=rope_base)
            self.register_buffer("rope_cos", cos, persistent=False)
            self.register_buffer("rope_sin", sin, persistent=False)

    def forward(
        self,
        x: torch.Tensor,
        kv_cache: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        force_mode: Optional[str] = None,
    ) -> Tuple[torch.Tensor, Optional[Tuple[torch.Tensor, torch.Tensor]]]:
        """Forward pass for Causal Self-Attention.

        Args:
            x: Input tensor of shape (batch_size, seq_len, d_model)
            kv_cache: Optional cached (past_k, past_v) from previous generation steps
            force_mode: Optional override to force 'manual' or 'fused' execution path

        Returns:
            output: Attended representation of shape (batch_size, seq_len, d_model)
            new_kv_cache: Updated (key, value) cache tensors
        """
        b, s, d = x.shape
        offset = 0

        # Project Q, K, V
        q = self.q_proj(x).view(b, s, self.n_heads, self.d_k).transpose(1, 2)  # (b, h, s, d_k)
        k = self.k_proj(x).view(b, s, self.n_heads, self.d_k).transpose(1, 2)  # (b, h, s, d_k)
        v = self.v_proj(x).view(b, s, self.n_heads, self.d_k).transpose(1, 2)  # (b, h, s, d_k)

        # If KV cache is provided (incremental autoregressive generation)
        if kv_cache is not None:
            past_k, past_v = kv_cache
            offset = past_k.shape[2]

        # Apply RoPE if enabled
        if self.use_rope:
            q, k = apply_rotary_emb(q, k, self.rope_cos, self.rope_sin, offset=offset)

        # Update KV cache
        if kv_cache is not None:
            k = torch.cat([past_k, k], dim=2)
            v = torch.cat([past_v, v], dim=2)
        new_kv_cache = (k, v)

        total_kv_len = k.shape[2]
        mode = force_mode or self.attn_mode

        # Execute attention kernel
        if mode == "fused" and offset == 0 and s == total_kv_len:
            # Standard PyTorch scaled dot-product attention with fused causal kernel
            drop_p = self.dropout.p if self.training else 0.0
            out = F.scaled_dot_product_attention(q, k, v, is_causal=True, dropout_p=drop_p)
        else:
            # Manual explicit causal masked attention path
            # Q @ K^T / sqrt(d_k)
            scores = torch.matmul(q, k.transpose(-2, -1)) / math.sqrt(self.d_k)  # (b, h, s, total_kv_len)

            # Apply explicit causal mask
            if s == total_kv_len:
                mask = self.causal_mask[:, :, :s, :s]
                scores = scores.masked_fill(mask == 0, float("-inf"))
            elif s < total_kv_len:
                # Incremental step: current token attends to all past tokens plus itself
                pass

            attn_weights = torch.softmax(scores, dim=-1)
            attn_weights = self.dropout(attn_weights)
            out = torch.matmul(attn_weights, v)  # (b, h, s, d_k)

        # Recombine heads
        out = out.transpose(1, 2).contiguous().view(b, s, d)
        return self.out_proj(out), new_kv_cache

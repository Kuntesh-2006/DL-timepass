"""Transformer Decoder Block using Pre-LayerNorm / RMSNorm in plain PyTorch (Rule 3).

Rule 3 Compliance:
- Pre-norm residual decoder architecture.
- Modular normalization: Root Mean Square Layer Normalization (RMSNorm) and standard LayerNorm.
- Modular feed-forward activations: SwiGLU (LLaMA/Mistral style) and standard GELU.
"""

from typing import Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F
from src.model.attention import CausalSelfAttention


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization (Zhang & Sennrich, 2019).

    Scales inputs by root-mean-square statistic without mean subtraction, saving ~20% FLOPs.
    """

    def __init__(self, dim: int, eps: float = 1e-5):
        super().__init__()
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        variance = x.pow(2).mean(-1, keepdim=True)
        return x * torch.rsqrt(variance + self.eps) * self.weight


class SwiGLUFeedForward(nn.Module):
    """SwiGLU Feed-Forward Network: Swish(x * W_gate) * (x * W_up) * W_down."""

    def __init__(self, d_model: int = 512, d_ff: int = 2048, dropout: float = 0.1):
        super().__init__()
        self.w_gate = nn.Linear(d_model, d_ff, bias=False)
        self.w_up = nn.Linear(d_model, d_ff, bias=False)
        self.w_down = nn.Linear(d_ff, d_model, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate = F.silu(self.w_gate(x))
        up = self.w_up(x)
        return self.dropout(self.w_down(gate * up))


class GELUFeedForward(nn.Module):
    """Standard Two-Layer GELU Feed-Forward Network."""

    def __init__(self, d_model: int = 512, d_ff: int = 2048, dropout: float = 0.1):
        super().__init__()
        self.w_1 = nn.Linear(d_model, d_ff, bias=False)
        self.w_2 = nn.Linear(d_ff, d_model, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.dropout(self.w_2(F.gelu(self.w_1(x))))


class TransformerBlock(nn.Module):
    """Pre-norm Decoder Transformer Block with residual connections."""

    def __init__(
        self,
        d_model: int = 512,
        n_heads: int = 8,
        d_ff: int = 2048,
        max_seq_len: int = 512,
        dropout: float = 0.1,
        use_rope: bool = True,
        rope_base: float = 10000.0,
        activation: str = "swiglu",
        norm_type: str = "rmsnorm",
        norm_eps: float = 1e-5,
        attn_mode: str = "fused",
    ):
        super().__init__()

        # Normalization layers
        if norm_type.lower() == "rmsnorm":
            self.norm1 = RMSNorm(d_model, eps=norm_eps)
            self.norm2 = RMSNorm(d_model, eps=norm_eps)
        else:
            self.norm1 = nn.LayerNorm(d_model, eps=norm_eps)
            self.norm2 = nn.LayerNorm(d_model, eps=norm_eps)

        # Attention layer
        self.attn = CausalSelfAttention(
            d_model=d_model,
            n_heads=n_heads,
            max_seq_len=max_seq_len,
            dropout=dropout,
            use_rope=use_rope,
            rope_base=rope_base,
            attn_mode=attn_mode,
        )

        # Feed-forward network
        if activation.lower() == "swiglu":
            self.ffn = SwiGLUFeedForward(d_model=d_model, d_ff=d_ff, dropout=dropout)
        else:
            self.ffn = GELUFeedForward(d_model=d_model, d_ff=d_ff, dropout=dropout)

    def forward(
        self,
        x: torch.Tensor,
        kv_cache: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        force_mode: Optional[str] = None,
    ) -> Tuple[torch.Tensor, Optional[Tuple[torch.Tensor, torch.Tensor]]]:
        """Pre-norm forward pass with residual additions: x = x + Attn(Norm(x)); x = x + FFN(Norm(x))."""
        normed_1 = self.norm1(x)
        attn_out, new_kv = self.attn(normed_1, kv_cache=kv_cache, force_mode=force_mode)
        x = x + attn_out

        normed_2 = self.norm2(x)
        ffn_out = self.ffn(normed_2)
        x = x + ffn_out

        return x, new_kv

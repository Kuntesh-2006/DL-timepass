"""Decoder-only Transformer built strictly in plain PyTorch (Rules 2 & 3)."""

from src.model.attention import CausalSelfAttention
from src.model.block import TransformerBlock
from src.model.generation import generate_tokens
from src.model.transformer import DecoderOnlyTransformer, ModelConfig

__all__ = [
    "CausalSelfAttention",
    "TransformerBlock",
    "DecoderOnlyTransformer",
    "ModelConfig",
    "generate_tokens",
]

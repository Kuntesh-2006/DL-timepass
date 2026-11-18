"""Decoder-only Transformer in plain PyTorch (Standard Band: 25-50M parameters).

Rules 2 & 3:
- Randomly initialized weights with fixed seed.
- ZERO pretrained LM weights.
- Plain PyTorch (basic layers only, no HuggingFace AutoModel).
"""

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
from typing import Dict, Optional
import torch
import torch.nn as nn
from src.model.block import RMSNorm, TransformerBlock


@dataclass
class ModelConfig:
    """Standard Band Transformer Architecture Configuration."""
    vocab_size: int = 16384
    max_seq_len: int = 512
    d_model: int = 512
    n_layers: int = 8
    n_heads: int = 8
    d_ff: int = 2048
    dropout: float = 0.1
    tie_embeddings: bool = True
    seed: int = 42


class DecoderOnlyTransformer(nn.Module):
    """Plain PyTorch Decoder-Only Transformer for Domain ML Education Assistant."""

    def __init__(self, config: Optional[ModelConfig] = None):
        super().__init__()
        self.config = config or ModelConfig()

        # Positional and Token Embeddings
        self.tok_embeddings = nn.Embedding(self.config.vocab_size, self.config.d_model)
        self.pos_embeddings = nn.Embedding(self.config.max_seq_len, self.config.d_model)
        self.dropout = nn.Dropout(self.config.dropout)

        # 8 Decoder Transformer Blocks
        self.layers = nn.ModuleList([
            TransformerBlock(
                d_model=self.config.d_model,
                n_heads=self.config.n_heads,
                d_ff=self.config.d_ff,
                max_seq_len=self.config.max_seq_len,
                dropout=self.config.dropout,
            )
            for _ in range(self.config.n_layers)
        ])

        # Final Normalization and Output Head
        self.final_norm = RMSNorm(self.config.d_model)
        self.lm_head = nn.Linear(self.config.d_model, self.config.vocab_size, bias=False)

        if self.config.tie_embeddings:
            self.lm_head.weight = self.tok_embeddings.weight

        # Rule 2: Strictly randomly initialize weights with fixed seed
        self.init_weights(self.config.seed)

    def init_weights(self, seed: int = 42):
        """Deterministically initialize model weights from scratch with fixed seed."""
        torch.manual_seed(seed)
        for module in self.modules():
            if isinstance(module, nn.Linear):
                torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
                if module.bias is not None:
                    torch.nn.init.zeros_(module.bias)
            elif isinstance(module, nn.Embedding):
                torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def count_parameters(self) -> Dict[str, int]:
        """Count total and trainable parameters in the model."""
        total = sum(p.numel() for p in self.parameters())
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        return {"total_parameters": total, "trainable_parameters": trainable}

    def forward(self, input_ids: torch.Tensor, targets: Optional[torch.Tensor] = None):
        """Forward pass computing token logits and optional cross-entropy loss."""
        b, s = input_ids.shape
        assert s <= self.config.max_seq_len, f"Sequence length {s} exceeds max_seq_len {self.config.max_seq_len}"

        positions = torch.arange(0, s, device=input_ids.device).unsqueeze(0)
        x = self.tok_embeddings(input_ids) + self.pos_embeddings(positions)
        x = self.dropout(x)

        for layer in self.layers:
            x = layer(x)

        x = self.final_norm(x)
        logits = self.lm_head(x)

        loss = None
        if targets is not None:
            loss = nn.functional.cross_entropy(
                logits.view(-1, self.config.vocab_size),
                targets.view(-1),
                ignore_index=-100,
            )

        return logits, loss

    def save_init_manifest(self, output_path: Path) -> Dict[str, str]:
        """Save initialization parameters and SHA-256 hash manifest (Rule 2)."""
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        # Temporary buffer to compute state_dict hash
        state_dict_bytes = bytearray()
        for k, v in sorted(self.state_dict().items()):
            state_dict_bytes.extend(k.encode("utf-8"))
            state_dict_bytes.extend(v.cpu().numpy().tobytes())

        sha256_hash = hashlib.sha256(state_dict_bytes).hexdigest()
        manifest = {
            "initialization_seed": self.config.seed,
            "architecture": "pure_pytorch_decoder_only",
            "parameters": self.count_parameters(),
            "config": self.config.__dict__,
            "init_checkpoint_sha256": sha256_hash,
            "status": "randomly_initialized_from_scratch",
        }

        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(manifest, f, indent=2)

        return manifest

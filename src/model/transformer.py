"""Decoder-only Transformer in plain PyTorch (Standard Band: 25-50M parameters).

Rules 2 & 3 Compliance:
- Strictly randomly initialized from scratch with fixed seed (Rule 2).
- Pure PyTorch implementation (torch.nn.Module, basic layers, zero Hugging Face AutoModel).
- Config-driven architecture supporting RoPE/learned positions, SwiGLU/GELU, RMSNorm/LayerNorm, and weight tying.
"""

from dataclasses import asdict, dataclass
import hashlib
import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union
import yaml

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.model.block import RMSNorm, TransformerBlock


@dataclass
class ModelConfig:
    """Standard Band Transformer Architecture Configuration."""
    name: str = "compact-domain-llm-42m"
    architecture: str = "decoder_only"
    vocab_size: int = 16384
    max_seq_len: int = 512
    d_model: int = 512
    n_layers: int = 8
    n_heads: int = 8
    d_ff: int = 2048
    dropout: float = 0.1
    positional_encoding: str = "rope"  # 'rope' or 'learned'
    rope_base: float = 10000.0
    activation: str = "swiglu"         # 'swiglu' or 'gelu'
    norm_type: str = "rmsnorm"         # 'rmsnorm' or 'layernorm'
    norm_eps: float = 1e-5
    tie_embeddings: bool = True        # Tie tok_embeddings with lm_head
    attn_mode: str = "fused"           # 'fused' or 'manual'
    seed: int = 42
    init_std: float = 0.02
    scale_residual_init: bool = True


class DecoderOnlyTransformer(nn.Module):
    """Plain PyTorch Decoder-Only Transformer for Domain ML Education Assistant."""

    def __init__(self, config: Optional[ModelConfig] = None):
        super().__init__()
        self.config = config or ModelConfig()

        # 1. Token Embeddings
        self.tok_embeddings = nn.Embedding(self.config.vocab_size, self.config.d_model)

        # 2. Positional Embeddings (if learned positions; otherwise None for RoPE)
        use_rope = (self.config.positional_encoding.lower() == "rope")
        if not use_rope:
            self.pos_embeddings = nn.Embedding(self.config.max_seq_len, self.config.d_model)
        else:
            self.pos_embeddings = None

        self.dropout = nn.Dropout(self.config.dropout)

        # 3. Pre-norm Decoder Transformer Blocks
        self.layers = nn.ModuleList([
            TransformerBlock(
                d_model=self.config.d_model,
                n_heads=self.config.n_heads,
                d_ff=self.config.d_ff,
                max_seq_len=self.config.max_seq_len,
                dropout=self.config.dropout,
                use_rope=use_rope,
                rope_base=self.config.rope_base,
                activation=self.config.activation,
                norm_type=self.config.norm_type,
                norm_eps=self.config.norm_eps,
                attn_mode=self.config.attn_mode,
            )
            for _ in range(self.config.n_layers)
        ])

        # 4. Final Normalization Layer
        if self.config.norm_type.lower() == "rmsnorm":
            self.final_norm = RMSNorm(self.config.d_model, eps=self.config.norm_eps)
        else:
            self.final_norm = nn.LayerNorm(self.config.d_model, eps=self.config.norm_eps)

        # 5. Language Model Head
        self.lm_head = nn.Linear(self.config.d_model, self.config.vocab_size, bias=False)

        # 6. Weight tying (if enabled in config)
        if self.config.tie_embeddings:
            self.lm_head.weight = self.tok_embeddings.weight

        # 7. Initialize weights deterministically from scratch (Rule 2)
        self.init_weights(self.config.seed)

    @classmethod
    def from_yaml(cls, yaml_path: Path) -> "DecoderOnlyTransformer":
        """Instantiate model directly from YAML configuration file."""
        with open(yaml_path, "r", encoding="utf-8") as f:
            raw = yaml.safe_load(f)

        m_cfg = raw.get("model", {})
        init_cfg = raw.get("initialization", {})

        cfg = ModelConfig(
            name=m_cfg.get("name", "compact-domain-llm-42m"),
            architecture=m_cfg.get("architecture", "decoder_only"),
            vocab_size=m_cfg.get("vocab_size", 16384),
            max_seq_len=m_cfg.get("max_seq_len", 512),
            d_model=m_cfg.get("d_model", 512),
            n_layers=m_cfg.get("n_layers", 8),
            n_heads=m_cfg.get("n_heads", 8),
            d_ff=m_cfg.get("d_ff", 2048),
            dropout=m_cfg.get("dropout", 0.1),
            positional_encoding=m_cfg.get("positional_encoding", "rope"),
            rope_base=m_cfg.get("rope_base", 10000.0),
            activation=m_cfg.get("activation", "swiglu"),
            norm_type=m_cfg.get("norm_type", "rmsnorm"),
            norm_eps=m_cfg.get("norm_eps", 1e-5),
            tie_embeddings=m_cfg.get("tie_embeddings", True),
            attn_mode=m_cfg.get("attn_mode", "fused"),
            seed=init_cfg.get("fixed_seed", 42),
            init_std=init_cfg.get("weight_init_std", 0.02),
            scale_residual_init=init_cfg.get("scale_residual_init", True),
        )
        return cls(cfg)

    def init_weights(self, seed: int = 42):
        """Deterministically initialize model weights with normal(0, 0.02) and scaled residual projections."""
        torch.manual_seed(seed)
        scale_factor = 1.0 / math.sqrt(2 * self.config.n_layers) if self.config.scale_residual_init else 1.0

        for name, module in self.named_modules():
            if isinstance(module, nn.Linear):
                std = self.config.init_std
                # Scale residual projection layers (out_proj in attention, w_down/w_2 in FFN)
                if any(suffix in name for suffix in ["out_proj", "w_down", "w_2"]):
                    std = std * scale_factor

                nn.init.normal_(module.weight, mean=0.0, std=std)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

            elif isinstance(module, nn.Embedding):
                nn.init.normal_(module.weight, mean=0.0, std=self.config.init_std)

            elif isinstance(module, (RMSNorm, nn.LayerNorm)):
                if hasattr(module, "weight") and module.weight is not None:
                    nn.init.ones_(module.weight)
                if hasattr(module, "bias") and module.bias is not None:
                    nn.init.zeros_(module.bias)

    def count_parameters(self) -> Dict[str, Any]:
        """Generate precise per-module parameter breakdown and totals."""
        total_params = sum(p.numel() for p in self.parameters())
        trainable_params = sum(p.numel() for p in self.parameters() if p.requires_grad)

        # Unique parameters accounting for weight tying
        unique_params = sum(p.numel() for p in set(self.parameters()))

        breakdown = {}
        breakdown["tok_embeddings"] = self.tok_embeddings.weight.numel()
        if self.pos_embeddings is not None:
            breakdown["pos_embeddings"] = self.pos_embeddings.weight.numel()

        layers_total = 0
        for i, layer in enumerate(self.layers):
            layer_params = sum(p.numel() for p in layer.parameters())
            breakdown[f"layer_{i}"] = layer_params
            layers_total += layer_params

        breakdown["layers_total"] = layers_total
        breakdown["final_norm"] = sum(p.numel() for p in self.final_norm.parameters())
        breakdown["lm_head"] = 0 if self.config.tie_embeddings else self.lm_head.weight.numel()

        non_embedding_params = total_params - self.tok_embeddings.weight.numel()
        if self.pos_embeddings is not None:
            non_embedding_params -= self.pos_embeddings.weight.numel()

        return {
            "total_parameters": total_params,
            "unique_parameters": unique_params,
            "trainable_parameters": trainable_params,
            "non_embedding_parameters": non_embedding_params,
            "module_breakdown": breakdown,
        }

    def forward(
        self,
        input_ids: torch.Tensor,
        targets: Optional[torch.Tensor] = None,
        kv_caches: Optional[List[Tuple[torch.Tensor, torch.Tensor]]] = None,
        use_cache: bool = False,
        force_mode: Optional[str] = None,
        return_layer_outputs: bool = False,
    ) -> Union[
        Tuple[torch.Tensor, Optional[torch.Tensor]],
        Tuple[torch.Tensor, Optional[torch.Tensor], Optional[List[Tuple[torch.Tensor, torch.Tensor]]], Optional[List[torch.Tensor]]]
    ]:
        """Forward pass supporting causal autoregressive token modeling.

        Args:
            input_ids: (batch_size, seq_len) token indices
            targets: (batch_size, seq_len) target indices shifted internally for cross-entropy
            kv_caches: List of (past_k, past_v) tuples for each decoder block
            use_cache: Whether to return updated KV caches for incremental decoding
            force_mode: Override attention mode ('manual' or 'fused')
            return_layer_outputs: If True, returns hidden state tensors after each layer for testing

        Returns:
            (logits, loss) by default, or (logits, loss, new_kv_caches, layer_outputs) if use_cache/return_layer_outputs is True.
        """
        b, s = input_ids.shape
        assert s <= self.config.max_seq_len, f"Sequence length {s} exceeds max_seq_len {self.config.max_seq_len}"

        x = self.tok_embeddings(input_ids)
        if self.pos_embeddings is not None:
            positions = torch.arange(0, s, device=input_ids.device).unsqueeze(0)
            x = x + self.pos_embeddings(positions)

        x = self.dropout(x)

        new_kv_caches = []
        layer_outputs = [] if return_layer_outputs else None

        for i, layer in enumerate(self.layers):
            layer_kv = kv_caches[i] if kv_caches is not None else None
            x, new_kv = layer(x, kv_cache=layer_kv, force_mode=force_mode)
            new_kv_caches.append(new_kv)
            if return_layer_outputs:
                layer_outputs.append(x)

        x = self.final_norm(x)
        logits = self.lm_head(x)

        loss = None
        if targets is not None:
            # Shift labels by one for standard autoregressive cross-entropy
            shift_logits = logits[:, :-1, :].contiguous()
            shift_targets = targets[:, 1:].contiguous()
            loss = F.cross_entropy(
                shift_logits.view(-1, self.config.vocab_size),
                shift_targets.view(-1),
                ignore_index=-100,
            )

        if use_cache or kv_caches is not None or return_layer_outputs:
            return logits, loss, new_kv_caches, layer_outputs
        return logits, loss

    def save_init_manifest(self, output_path: Path) -> Dict[str, Any]:
        """Backward-compatible alias for save_init_evidence."""
        ev = self.save_init_evidence(output_path)
        return {
            "initialization_seed": ev["initialization_seed"],
            "architecture": ev["architecture"],
            "parameters": ev["parameters"],
            "config": ev["config"],
            "init_checkpoint_sha256": ev["first_checkpoint_sha256"],
            "status": "randomly_initialized_from_scratch",
        }

    def save_init_evidence(self, output_path: Path) -> Dict[str, Any]:
        """Save cryptographic initialization evidence: seed, config hash, and checkpoint SHA-256 (Rule 2)."""
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        # 1. State dict cryptographic SHA-256 hash
        state_dict_bytes = bytearray()
        for k, v in sorted(self.state_dict().items()):
            state_dict_bytes.extend(k.encode("utf-8"))
            state_dict_bytes.extend(v.detach().cpu().numpy().tobytes())
        checkpoint_sha256 = hashlib.sha256(state_dict_bytes).hexdigest()

        # 2. Config SHA-256 hash
        config_dict = asdict(self.config)
        config_json_str = json.dumps(config_dict, sort_keys=True)
        config_sha256 = hashlib.sha256(config_json_str.encode("utf-8")).hexdigest()

        param_counts = self.count_parameters()

        evidence = {
            "model_name": self.config.name,
            "architecture": "pure_pytorch_decoder_only_transformer",
            "initialization_seed": self.config.seed,
            "config_sha256": config_sha256,
            "first_checkpoint_sha256": checkpoint_sha256,
            "parameters": {
                "total": param_counts["total_parameters"],
                "unique": param_counts["unique_parameters"],
                "trainable": param_counts["trainable_parameters"],
                "non_embedding": param_counts["non_embedding_parameters"],
            },
            "config": config_dict,
            "rule_2_attestation": "Weights deterministically initialized from scratch via PyTorch normal(0, 0.02) with scaled residuals. Zero pretrained LM weights loaded.",
        }

        with open(output_path, "w", encoding="utf-8") as f:
            json.dump(evidence, f, indent=2)

        return evidence

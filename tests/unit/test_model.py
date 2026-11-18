"""Unit tests for pure PyTorch Transformer architecture (Rules 2 & 3)."""

import torch
from src.model.attention import CausalSelfAttention
from src.model.block import TransformerBlock
from src.model.generation import generate_tokens
from src.model.transformer import DecoderOnlyTransformer, ModelConfig


def test_causal_self_attention():
    """Test causal self-attention forward pass and shape preservation."""
    b, s, d = 2, 16, 64
    attn = CausalSelfAttention(d_model=d, n_heads=4, max_seq_len=32)
    x = torch.randn(b, s, d)
    out = attn(x)
    assert out.shape == (b, s, d), f"Expected shape {(b, s, d)}, got {out.shape}"


def test_transformer_block():
    """Test individual transformer decoder block forward pass."""
    b, s, d = 2, 8, 64
    block = TransformerBlock(d_model=d, n_heads=4, d_ff=128, max_seq_len=32)
    x = torch.randn(b, s, d)
    out = block(x)
    assert out.shape == (b, s, d)


def test_student_model_parameters_and_scratch_init(tmp_path):
    """Test standard band model instantiation and parameter budgeting (Rule 2)."""
    # Standard band test configuration
    config = ModelConfig(
        vocab_size=16384,
        max_seq_len=512,
        d_model=512,
        n_layers=8,
        n_heads=8,
        d_ff=2048,
        seed=42,
    )
    model = DecoderOnlyTransformer(config)
    params = model.count_parameters()
    total_m = params["total_parameters"] / 1e6

    # Verify standard band constraint: 25M - 50M parameters
    assert 25.0 <= total_m <= 50.0, f"Model parameters {total_m:.2f}M outside Standard Band (25-50M)"

    # Verify forward pass
    input_ids = torch.randint(0, 1000, (2, 32))
    logits, loss = model(input_ids, targets=input_ids)
    assert logits.shape == (2, 32, config.vocab_size)
    assert loss is not None
    assert loss.item() > 0.0

    # Verify initialization manifest output (Rule 2)
    manifest_file = tmp_path / "init_manifest.json"
    manifest = model.save_init_manifest(manifest_file)
    assert manifest_file.exists()
    assert manifest["initialization_seed"] == 42
    assert "init_checkpoint_sha256" in manifest


def test_generation():
    """Test autoregressive token generation."""
    config = ModelConfig(vocab_size=100, max_seq_len=32, d_model=32, n_layers=2, n_heads=2, d_ff=64)
    model = DecoderOnlyTransformer(config)
    prompt = torch.tensor([[1, 2, 3]], dtype=torch.long)
    generated = generate_tokens(model, prompt, max_new_tokens=5, temperature=0.0, eos_token_id=-1)
    assert generated.shape == (1, 8)

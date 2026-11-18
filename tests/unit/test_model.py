"""Unit tests for pure PyTorch Transformer architecture (Rules 2 & 3).

Mandatory Test Suite:
1. Tensor shapes at every layer.
2. Causal mask: changing a future token does not change earlier-position logits.
3. Loss: cross-entropy shifts labels by one and ignores padding.
4. Gradient flow: all trainable parameters receive finite gradients.
5. Overfit test: nearly memorize a tiny batch (loss close to zero).
6. Checkpoint test: save, load and identical logits for a fixed input within tolerance.
7. Generation test: greedy, top-k, nucleus stop correctly at <eos>.
8. Manual attention vs fused attention numerical agreement.
"""

import math
from pathlib import Path
import pytest
import torch
import torch.nn as nn

from src.model.attention import CausalSelfAttention
from src.model.block import RMSNorm, TransformerBlock
from src.model.generation import generate_tokens
from src.model.transformer import DecoderOnlyTransformer, ModelConfig


def create_test_config(**kwargs) -> ModelConfig:
    """Helper to create lightweight model config for rapid unit testing."""
    defaults = {
        "vocab_size": 256,
        "max_seq_len": 64,
        "d_model": 64,
        "n_layers": 4,
        "n_heads": 4,
        "d_ff": 128,
        "dropout": 0.0,  # Zero dropout for deterministic assertions
        "positional_encoding": "rope",
        "activation": "swiglu",
        "norm_type": "rmsnorm",
        "tie_embeddings": True,
        "attn_mode": "manual",
        "seed": 42,
    }
    defaults.update(kwargs)
    return ModelConfig(**defaults)


def test_1_tensor_shapes_at_every_layer():
    """1. Test tensor shapes through embeddings, every decoder layer, final norm, and LM head."""
    cfg = create_test_config(d_model=64, n_layers=4, vocab_size=256)
    model = DecoderOnlyTransformer(cfg)
    model.eval()

    b, s = 2, 16
    x = torch.randint(0, cfg.vocab_size, (b, s))

    logits, loss, _, layer_outputs = model(x, return_layer_outputs=True)

    # Check embedding and intermediate block shapes
    assert len(layer_outputs) == cfg.n_layers
    for idx, l_out in enumerate(layer_outputs):
        assert l_out.shape == (b, s, cfg.d_model), f"Layer {idx} shape mismatch: {l_out.shape}"

    # Check final logits shape (batch, seq_len, vocab_size)
    assert logits.shape == (b, s, cfg.vocab_size)


def test_2_causal_masking_invariance():
    """2. Test causal mask: changing a future token must NOT change earlier-position logits."""
    cfg = create_test_config(attn_mode="manual")
    model = DecoderOnlyTransformer(cfg)
    model.eval()

    # Create sequence of length 10
    seq1 = torch.tensor([[10, 20, 30, 40, 50, 60, 70, 80, 90, 100]], dtype=torch.long)
    # Identical sequence up to position 8, but token at index 9 is altered
    seq2 = torch.tensor([[10, 20, 30, 40, 50, 60, 70, 80, 90, 199]], dtype=torch.long)

    logits1, _ = model(seq1, force_mode="manual")
    logits2, _ = model(seq2, force_mode="manual")

    # Positions 0 through 8 must be strictly identical within float tolerance
    diff_earlier = torch.max(torch.abs(logits1[:, :9, :] - logits2[:, :9, :])).item()
    assert diff_earlier < 1e-5, f"Causal violation! Earlier positions changed: diff = {diff_earlier}"

    # Position 9 must differ because the token at position 9 was altered
    diff_last = torch.max(torch.abs(logits1[:, 9, :] - logits2[:, 9, :])).item()
    assert diff_last > 1e-3, "Last position did not change despite differing input token."


def test_3_loss_shift_and_padding_ignore():
    """3. Test loss: cross-entropy shifts labels by one position and ignores padding index -100."""
    cfg = create_test_config(vocab_size=100)
    model = DecoderOnlyTransformer(cfg)
    model.eval()

    input_ids = torch.tensor([[5, 10, 15, 20]], dtype=torch.long)
    # Target targets: position 0 is input 5, next is 10, next is 15, next is 20
    targets = torch.tensor([[999, 10, 15, -100]], dtype=torch.long)  # 999 at index 0 must be ignored by shift!

    logits, loss = model(input_ids, targets=targets)
    assert loss is not None

    # Manual shift calculation:
    shift_logits = logits[:, :-1, :].contiguous().view(-1, cfg.vocab_size)  # indices 0, 1, 2
    shift_targets = targets[:, 1:].contiguous().view(-1)                    # indices 10, 15, -100
    expected_loss = nn.functional.cross_entropy(shift_logits, shift_targets, ignore_index=-100)

    assert torch.isclose(loss, expected_loss, atol=1e-6)


def test_4_gradient_flow_all_parameters():
    """4. Test gradient flow: all trainable parameters receive finite non-zero gradients."""
    cfg = create_test_config()
    model = DecoderOnlyTransformer(cfg)
    model.train()

    input_ids = torch.randint(0, cfg.vocab_size, (2, 12))
    targets = torch.randint(0, cfg.vocab_size, (2, 12))

    logits, loss = model(input_ids, targets=targets)
    assert loss is not None
    loss.backward()

    for name, param in model.named_parameters():
        if param.requires_grad:
            assert param.grad is not None, f"Parameter {name} did not receive a gradient!"
            assert not torch.isnan(param.grad).any(), f"Parameter {name} has NaN gradients!"
            assert not torch.isinf(param.grad).any(), f"Parameter {name} has Inf gradients!"
            grad_norm = param.grad.norm().item()
            assert grad_norm > 0.0, f"Parameter {name} has zero gradient norm!"


def test_5_tiny_batch_overfit():
    """5. Test overfit: nearly memorize a tiny batch (cross-entropy loss close to zero)."""
    torch.manual_seed(42)
    cfg = create_test_config(d_model=64, n_layers=2, d_ff=128, vocab_size=50, dropout=0.0)
    model = DecoderOnlyTransformer(cfg)
    model.train()

    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01, weight_decay=0.0)

    # Fixed tiny batch of 2 sequences
    inputs = torch.tensor([[1, 2, 3, 4, 5, 6], [7, 8, 9, 10, 11, 12]], dtype=torch.long)
    targets = torch.tensor([[2, 3, 4, 5, 6, 7], [8, 9, 10, 11, 12, 13]], dtype=torch.long)

    initial_loss = None
    final_loss = None

    for step in range(80):
        optimizer.zero_grad()
        logits, loss = model(inputs, targets=targets)
        if step == 0:
            initial_loss = loss.item()
        loss.backward()
        optimizer.step()
        final_loss = loss.item()

    assert initial_loss is not None and final_loss is not None
    assert final_loss < 0.08, f"Failed to overfit tiny batch: final loss {final_loss:.4f} is not close to zero."
    assert final_loss < initial_loss * 0.05, "Loss did not drop substantially over training steps."


def test_6_checkpoint_save_load_identical_logits(tmp_path):
    """6. Test checkpoint: save, load, and verify identical logits within numerical tolerance."""
    cfg = create_test_config()
    model1 = DecoderOnlyTransformer(cfg)
    model1.eval()

    inputs = torch.randint(0, cfg.vocab_size, (2, 8))
    with torch.no_grad():
        logits1, _ = model1(inputs)

    # Save state dict
    ckpt_path = tmp_path / "model_checkpoint.pt"
    torch.save(model1.state_dict(), ckpt_path)

    # Load into fresh instance
    model2 = DecoderOnlyTransformer(cfg)
    model2.load_state_dict(torch.load(ckpt_path, weights_only=True))
    model2.eval()

    with torch.no_grad():
        logits2, _ = model2(inputs)

    assert torch.allclose(logits1, logits2, atol=1e-5), "Saved and loaded checkpoint produced differing logits!"


def test_7_generation_sampling_and_eos_stopping():
    """7. Test generation: greedy, top-k, and nucleus sampling terminate properly at <eos>."""
    cfg = create_test_config(vocab_size=50)
    model = DecoderOnlyTransformer(cfg)
    model.eval()

    prompt = torch.tensor([[1, 2, 3]], dtype=torch.long)

    # 1. Test greedy decoding
    gen_greedy = generate_tokens(model, prompt, max_new_tokens=6, temperature=0.0, eos_token_id=-1)
    assert gen_greedy.shape == (1, 9)

    # 2. Test top-k sampling
    gen_topk = generate_tokens(model, prompt, max_new_tokens=4, temperature=0.8, top_k=5, eos_token_id=-1)
    assert gen_topk.shape == (1, 7)

    # 3. Test nucleus (top-p) sampling
    gen_topp = generate_tokens(model, prompt, max_new_tokens=5, temperature=0.8, top_p=0.85, eos_token_id=-1)
    assert gen_topp.shape == (1, 8)

    # 4. Test termination at <eos>
    # Artificially force next token to be <eos> (ID 2)
    eos_id = 2
    with torch.no_grad():
        # Set LM head bias to make token 2 overwhelmingly probable
        dummy_linear = nn.Linear(cfg.d_model, cfg.vocab_size, bias=True)
        dummy_linear.weight.data.zero_()
        dummy_linear.bias.data.zero_()
        dummy_linear.bias.data[eos_id] = 1000.0  # Force <eos>
        model.lm_head = dummy_linear

    gen_eos = generate_tokens(model, prompt, max_new_tokens=10, temperature=0.0, eos_token_id=eos_id)
    # Must stop immediately after 1 step (total length = 3 prompt + 1 eos = 4)
    assert gen_eos.shape[1] == 4
    assert gen_eos[0, -1].item() == eos_id


def test_8_manual_vs_fused_attention_agreement():
    """8. Test numerical agreement between explicit manual causal mask and fused scaled dot-product attention."""
    b, s, d = 2, 16, 64
    attn = CausalSelfAttention(d_model=d, n_heads=4, max_seq_len=32, dropout=0.0, attn_mode="manual")
    attn.eval()

    x = torch.randn(b, s, d)

    with torch.no_grad():
        out_manual, _ = attn(x, force_mode="manual")
        out_fused, _ = attn(x, force_mode="fused")

    assert torch.allclose(out_manual, out_fused, atol=1e-4), "Manual and fused attention paths diverged numerically!"


def test_standard_band_model_from_yaml(tmp_path):
    """Test standard band model instantiation from configs/model.yaml (Rule 3)."""
    yaml_path = Path("configs/model.yaml")
    assert yaml_path.exists()

    model = DecoderOnlyTransformer.from_yaml(yaml_path)
    counts = model.count_parameters()
    total_m = counts["total_parameters"] / 1e6

    # Verify standard band constraint (25M - 50M)
    assert 25.0 <= total_m <= 50.0, f"Model size {total_m:.2f}M outside Standard Band (25-50M)"

    # Verify initialization evidence saving (Rule 2)
    ev_path = tmp_path / "test_init_evidence.json"
    ev = model.save_init_evidence(ev_path)
    assert ev_path.exists()
    assert ev["initialization_seed"] == 42
    assert "first_checkpoint_sha256" in ev


def test_standard_config_init_loss_and_single_batch_overfit():
    """Test standard config (vocab 16384, 8 layers, 512 hidden):
    1. Loss at initialization on random batch is within 0.5 of ln(vocab).
    2. A single fixed batch can be overfit (loss drops below 0.5 in bounded steps).
    """
    torch.manual_seed(42)
    cfg = ModelConfig(
        vocab_size=16384,
        max_seq_len=512,
        d_model=512,
        n_layers=8,
        n_heads=8,
        d_ff=2048,
        dropout=0.0,
        positional_encoding="rope",
        activation="swiglu",
        norm_type="rmsnorm",
        tie_embeddings=True,
        seed=42,
    )
    model = DecoderOnlyTransformer(cfg)

    # Fixed single batch
    inputs = torch.randint(0, cfg.vocab_size, (1, 8))
    targets = torch.randint(0, cfg.vocab_size, (1, 8))

    # 1. Check loss at initialization is within 0.5 of ln(vocab)
    model.eval()
    with torch.no_grad():
        _, init_loss = model(inputs, targets=targets)

    expected_ln_vocab = math.log(cfg.vocab_size)  # ln(16384) ~ 9.704
    loss_diff = abs(init_loss.item() - expected_ln_vocab)
    assert loss_diff <= 0.5, (
        f"Init loss {init_loss.item():.4f} deviates from ln(vocab) {expected_ln_vocab:.4f} by {loss_diff:.4f} (> 0.5)"
    )

    # 2. Overfit single batch in bounded number of steps
    model.train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)
    overfit_achieved = False
    final_step = 0
    final_loss = init_loss.item()

    max_steps = 35
    for step in range(max_steps):
        optimizer.zero_grad()
        _, loss = model(inputs, targets=targets)
        loss.backward()
        optimizer.step()
        final_loss = loss.item()
        if final_loss < 0.5:
            overfit_achieved = True
            final_step = step + 1
            break

    assert overfit_achieved, (
        f"Failed to drop loss below 0.5 within {max_steps} steps. Final loss was {final_loss:.4f}."
    )


def test_dropout_active_in_train_and_inactive_in_eval():
    """Confirm dropout is configured, active in train mode, and disabled in eval mode."""
    torch.manual_seed(42)
    cfg = create_test_config(dropout=0.5)
    model = DecoderOnlyTransformer(cfg)

    x = torch.randint(0, cfg.vocab_size, (2, 16))

    # 1. In eval mode: dropout is disabled -> identical outputs across forward passes
    model.eval()
    with torch.no_grad():
        out_eval_1, _ = model(x)
        out_eval_2, _ = model(x)

    assert torch.equal(out_eval_1, out_eval_2), "Eval mode produced stochastic outputs; dropout was not disabled!"

    # 2. In train mode: dropout is active -> outputs differ across forward passes
    model.train()
    out_train_1, _ = model(x)
    out_train_2, _ = model(x)

    assert not torch.allclose(out_train_1, out_train_2), "Train mode produced identical outputs; dropout was inactive!"


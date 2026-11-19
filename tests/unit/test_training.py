"""Unit tests for Phase 5 training pipeline, datasets, schedules, and checkpointing."""

import math
from pathlib import Path
import numpy as np
import pytest
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from src.model.transformer import DecoderOnlyTransformer, ModelConfig
from src.training.checkpoint import load_checkpoint, save_checkpoint
from src.training.dataset import BinaryTokenDataset, ResumableShardDataLoader
from src.training.trainer import Trainer, TrainerConfig, configure_adamw_optimizer, get_cosine_lr


def test_binary_token_dataset(tmp_path):
    """Test memory-mapped binary shard loading, sequencing, and boundary handling."""
    shard_file = tmp_path / "dummy_tokens.bin"
    # Create 256 uint16 tokens: 0, 1, ..., 255
    data = np.arange(256, dtype=np.uint16)
    data.tofile(shard_file)

    seq_len = 32
    ds = BinaryTokenDataset(shard_file, seq_len=seq_len)
    assert len(ds) == 256 // 32  # 8 sequences

    input_ids, targets = ds[0]
    assert input_ids.shape == (32,)
    assert targets.shape == (32,)
    assert input_ids.dtype == torch.int64
    assert torch.equal(input_ids, targets)
    assert input_ids[0].item() == 0
    assert input_ids[-1].item() == 31

    # Test out of bounds index
    with pytest.raises(IndexError):
        _ = ds[8]


def test_cosine_lr_schedule():
    """Test cosine schedule with linear warmup."""
    base_lr = 1.0e-3
    min_lr = 1.0e-4
    warmup_steps = 10
    max_steps = 100

    # Step 0: warmup step 1/10
    lr_0 = get_cosine_lr(0, base_lr, min_lr, warmup_steps, max_steps)
    assert math.isclose(lr_0, base_lr * 0.1, rel_tol=1e-5)

    # Step 9 (end of warmup)
    lr_warm = get_cosine_lr(9, base_lr, min_lr, warmup_steps, max_steps)
    assert math.isclose(lr_warm, base_lr, rel_tol=1e-5)

    # Step max_steps: must hit min_lr
    lr_end = get_cosine_lr(max_steps, base_lr, min_lr, warmup_steps, max_steps)
    assert math.isclose(lr_end, min_lr, rel_tol=1e-5)


def test_adamw_optimizer_parameter_groups():
    """Verify weight decay is applied only to 2D+ weights and excluded from 1D biases and norms."""
    cfg = ModelConfig(vocab_size=100, max_seq_len=32, d_model=32, n_layers=2, n_heads=2, d_ff=64)
    model = DecoderOnlyTransformer(cfg)

    optimizer = configure_adamw_optimizer(model, lr=1e-3, weight_decay=0.1)
    assert len(optimizer.param_groups) == 2

    # Group 0: weight decay 0.1 (2D+ matrices)
    assert optimizer.param_groups[0]["weight_decay"] == 0.1
    for p in optimizer.param_groups[0]["params"]:
        assert p.dim() >= 2

    # Group 1: weight decay 0.0 (1D biases, norms)
    assert optimizer.param_groups[1]["weight_decay"] == 0.0
    for p in optimizer.param_groups[1]["params"]:
        assert p.dim() < 2


def test_checkpoint_save_and_load_state(tmp_path):
    """Test saving checkpoint with SHA-256 validation and restoring weights and optimizer state."""
    cfg = ModelConfig(vocab_size=50, max_seq_len=16, d_model=32, n_layers=1, n_heads=2, d_ff=64)
    model = DecoderOnlyTransformer(cfg)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.01)

    # Perform a dummy update
    inputs = torch.randint(0, 50, (2, 8))
    _, loss = model(inputs, targets=inputs)
    loss.backward()
    optimizer.step()

    ckpt_path = save_checkpoint(
        model=model,
        optimizer=optimizer,
        step=5,
        epoch=1,
        val_loss=2.5,
        output_dir=tmp_path,
    )
    assert ckpt_path.exists()
    meta_path = tmp_path / "checkpoint_step_5_meta.json"
    assert meta_path.exists()

    # Load into fresh instance
    model_loaded = DecoderOnlyTransformer(cfg)
    opt_loaded = torch.optim.AdamW(model_loaded.parameters(), lr=0.01)
    state = load_checkpoint(ckpt_path, model_loaded, opt_loaded)

    assert state["step"] == 5
    assert state["val_loss"] == 2.5

    # Check identical forward pass outputs
    model.eval()
    model_loaded.eval()
    with torch.no_grad():
        out1, _ = model(inputs)
        out2, _ = model_loaded(inputs)
    assert torch.allclose(out1, out2, atol=1e-6)


def test_pilot_trainer_execution(tmp_path):
    """Test bounded Trainer run with loss logging and validation evaluation."""
    shard_file = tmp_path / "test_tokens.bin"
    np.random.seed(42)
    tokens = np.random.randint(0, 50, size=512, dtype=np.uint16)
    tokens.tofile(shard_file)

    ds = BinaryTokenDataset(shard_file, seq_len=16)
    loader = DataLoader(ds, batch_size=2, shuffle=False)

    cfg = ModelConfig(vocab_size=50, max_seq_len=16, d_model=32, n_layers=1, n_heads=2, d_ff=64, dropout=0.0)
    model = DecoderOnlyTransformer(cfg)

    t_cfg = TrainerConfig(
        learning_rate=1e-3,
        min_learning_rate=1e-4,
        warmup_steps=2,
        max_steps=5,
        gradient_accumulation_steps=1,
        log_interval_steps=2,
        eval_interval_steps=5,
        checkpoint_dir=str(tmp_path),
        metric_tag="pilot",
    )

    trainer = Trainer(model=model, train_dataloader=loader, val_dataloader=loader, config=t_cfg)
    history = trainer.train()

    assert len(history) >= 2
    assert (tmp_path / "train_logs.jsonl").exists()
    assert (tmp_path / "train_metrics.csv").exists()
    assert (tmp_path / "checkpoint_step_5.pt").exists()


def test_full_eval_disables_batch_cap(tmp_path):
    """Verify that full_eval=True evaluates the entire validation split, ignoring max_eval_batches."""
    shard_file = tmp_path / "eval_tokens.bin"
    np.random.seed(42)
    tokens = np.random.randint(0, 50, size=512, dtype=np.uint16)
    tokens.tofile(shard_file)

    ds = BinaryTokenDataset(shard_file, seq_len=16)
    loader = DataLoader(ds, batch_size=2, shuffle=False)
    assert len(loader) == 16

    cfg = ModelConfig(vocab_size=50, max_seq_len=16, d_model=32, n_layers=1, n_heads=2, d_ff=64, dropout=0.0)
    model = DecoderOnlyTransformer(cfg)
    t_cfg = TrainerConfig(checkpoint_dir=str(tmp_path))
    trainer = Trainer(model=model, train_dataloader=loader, val_dataloader=loader, config=t_cfg)

    # Capped evaluation respects max_eval_batches
    capped_eval = trainer.evaluate(max_eval_batches=4, full_eval=False)
    assert capped_eval["batches_evaluated"] == 4
    assert capped_eval["full_eval"] is False

    # Full evaluation processes all batches across the validation set
    full_eval_res = trainer.evaluate(max_eval_batches=4, full_eval=True)
    assert full_eval_res["batches_evaluated"] == len(loader)
    assert full_eval_res["full_eval"] is True


def test_auto_resume_kill_mid_run_matches_loss(tmp_path):
    """Verify that pausing/killing mid-run and resuming from checkpoint reproduces exact final validation loss."""
    shard_file = tmp_path / "resume_tokens.bin"
    np.random.seed(42)
    tokens = np.random.randint(0, 100, size=1024, dtype=np.uint16)
    tokens.tofile(shard_file)

    cfg = ModelConfig(vocab_size=100, max_seq_len=16, d_model=32, n_layers=1, n_heads=2, d_ff=64, dropout=0.0, seed=42)

    # 1. Uninterrupted run: steps 0 to 20, saving checkpoint at step 10
    dir_a = tmp_path / "run_uninterrupted"
    dir_a.mkdir(parents=True, exist_ok=True)
    loader_train_a = ResumableShardDataLoader(shard_file, batch_size=2, seq_len=16, seed=42, shuffle=True)
    loader_val_a = ResumableShardDataLoader(shard_file, batch_size=2, seq_len=16, seed=123, shuffle=False)

    torch.manual_seed(42)
    model_a = DecoderOnlyTransformer(cfg)
    tcfg_a = TrainerConfig(
        learning_rate=1e-3,
        min_learning_rate=1e-4,
        warmup_steps=2,
        max_steps=20,
        log_interval_steps=5,
        eval_interval_steps=10,
        save_checkpoint_steps=10,
        checkpoint_dir=str(dir_a),
        metric_tag="uninterrupted",
    )
    trainer_a = Trainer(model=model_a, train_loader=loader_train_a, val_loader=loader_val_a, config=tcfg_a)
    trainer_a.train()
    eval_a = trainer_a.evaluate(full_eval=True)

    ckpt_step_10 = dir_a / "checkpoint_step_10.pt"
    assert ckpt_step_10.exists()

    # 2. Resumed run: fresh model with different initial seed, restored from step 10 checkpoint, run to 20
    dir_b = tmp_path / "run_resumed"
    dir_b.mkdir(parents=True, exist_ok=True)
    loader_train_b = ResumableShardDataLoader(shard_file, batch_size=2, seq_len=16, seed=42, shuffle=True)
    loader_val_b = ResumableShardDataLoader(shard_file, batch_size=2, seq_len=16, seed=123, shuffle=False)

    torch.manual_seed(9999)  # Intentionally perturbed initialization
    model_b = DecoderOnlyTransformer(cfg)
    tcfg_b = TrainerConfig(
        learning_rate=1e-3,
        min_learning_rate=1e-4,
        warmup_steps=2,
        max_steps=20,
        log_interval_steps=5,
        eval_interval_steps=10,
        save_checkpoint_steps=10,
        checkpoint_dir=str(dir_b),
        metric_tag="resumed",
    )
    trainer_b = Trainer(model=model_b, train_loader=loader_train_b, val_loader=loader_val_b, config=tcfg_b)

    # Resume from checkpoint
    trainer_b.resume_from_checkpoint(ckpt_step_10)
    assert trainer_b.current_step == 10
    trainer_b.train()
    eval_b = trainer_b.evaluate(full_eval=True)

    # Verify identical final validation loss
    loss_diff = abs(eval_a["val_loss"] - eval_b["val_loss"])
    assert math.isclose(eval_a["val_loss"], eval_b["val_loss"], abs_tol=1e-5), f"Resumed validation loss diverged: diff={loss_diff}"


def test_full_eval_covers_exact_split_tokens(tmp_path):
    """Verify full evaluation processes exactly the split's total valid prediction tokens."""
    shard_file = tmp_path / "exact_tokens.bin"
    np.random.seed(42)
    tokens = np.random.randint(0, 100, size=512, dtype=np.uint16)
    tokens.tofile(shard_file)

    seq_len = 16
    batch_size = 4
    # Compute ground-truth valid prediction tokens completely independently of Dataset/DataLoader:
    # A flat array of N tokens chunked into non-overlapping windows of length L yields floor(N/L) sequences.
    # In causal language modeling, target tokens are shifted by 1 (predicting t+1 from t), so each sequence
    # has exactly (L - 1) next-token prediction targets.
    total_tokens_in_file = len(tokens)
    expected_num_sequences = total_tokens_in_file // seq_len
    expected_tokens = expected_num_sequences * (seq_len - 1)
    expected_batches = math.ceil(expected_num_sequences / batch_size)

    ds = BinaryTokenDataset(shard_file, seq_len=seq_len)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False)

    cfg = ModelConfig(vocab_size=100, max_seq_len=seq_len, d_model=32, n_layers=1, n_heads=2, d_ff=64, dropout=0.0)
    model = DecoderOnlyTransformer(cfg)
    trainer = Trainer(model=model, train_dataloader=loader, val_dataloader=loader, config=TrainerConfig(checkpoint_dir=str(tmp_path)))

    eval_result = trainer.evaluate(full_eval=True)
    assert eval_result["total_tokens_evaluated"] == expected_tokens
    assert eval_result["batches_evaluated"] == expected_batches

    # Hand-written verification example (5 tokens, L=3, known answer: 2 tokens evaluated)
    # Array: [10, 20, 30, 40, 50]
    # Chunking with L=3 yields floor(5/3) = 1 non-overlapping sequence: [10, 20, 30] (remainder [40, 50] dropped).
    # Causal LM targets[:, 1:] predicts token 20 from 10, and 30 from 20.
    # Therefore, total evaluated prediction tokens is exactly (3 - 1) = 2 tokens.
    hw_file = tmp_path / "handwritten_tokens.bin"
    hw_tokens = np.array([10, 20, 30, 40, 50], dtype=np.uint16)
    hw_tokens.tofile(hw_file)

    hw_ds = BinaryTokenDataset(hw_file, seq_len=3)
    hw_loader = DataLoader(hw_ds, batch_size=1, shuffle=False)
    assert len(hw_loader) == 1

    hw_cfg = ModelConfig(vocab_size=100, max_seq_len=3, d_model=32, n_layers=1, n_heads=2, d_ff=64, dropout=0.0)
    hw_model = DecoderOnlyTransformer(hw_cfg)
    hw_dir = tmp_path / "hw_ckpts"
    hw_trainer = Trainer(model=hw_model, train_dataloader=hw_loader, val_dataloader=hw_loader, config=TrainerConfig(checkpoint_dir=str(hw_dir)))

    hw_eval = hw_trainer.evaluate(full_eval=True)
    assert hw_eval["total_tokens_evaluated"] == 2, f"Expected exactly 2 evaluated tokens for 5 tokens with L=3, got {hw_eval['total_tokens_evaluated']}"
    assert hw_eval["batches_evaluated"] == 1


def test_fp16_grad_scaler_cuda():
    """Verify FP16 mixed precision GradScaler behavior for CUDA hardware (e.g. NVIDIA T4).

    NVIDIA T4 (Turing arch) lacks native hardware BF16 tensor core acceleration,
    requiring FP16 with torch.amp.GradScaler to prevent gradient underflow.
    If no CUDA GPU is present, test is marked 'CUDA untested'.
    """
    if not torch.cuda.is_available():
        pytest.skip("CUDA untested: no CUDA GPU present")

    device = torch.device("cuda:0")
    scaler = torch.amp.GradScaler("cuda", enabled=True, init_scale=1024.0)

    model = nn.Linear(32, 16).to(device)
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01)
    x = torch.randn(8, 32, device=device) * 0.1

    # Forward with autocast on CUDA
    with torch.autocast(device_type="cuda", dtype=torch.float16, enabled=True):
        y = model(x).mean()

    assert scaler.is_enabled() is True
    scaler.scale(y).backward()

    # Unscale and step optimizer
    scaler.step(optimizer)
    scaler.update()

    # Verify gradients flowed and were updated
    assert model.weight.grad is not None
    assert not torch.isnan(model.weight.grad).any()

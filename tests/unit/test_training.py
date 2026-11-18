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
from src.training.dataset import BinaryTokenDataset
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

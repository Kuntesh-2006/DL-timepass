"""Phase 5 Verification Script: Uninterrupted 200-step training vs Resumed from step 100.

Verification Goal:
Ensure that training from step 0 to 200 uninterrupted yields the exact same
validation loss and model logits as pausing at step 100, reloading the checkpoint,
and training from step 100 to 200.
"""

from pathlib import Path
import sys

repo_root = Path(__file__).resolve().parent.parent
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))

import torch

from src.model.transformer import DecoderOnlyTransformer, ModelConfig
from src.training.dataset import ResumableShardDataLoader
from src.training.trainer import Trainer, TrainerConfig


def run_resume_verification():
    train_shard = repo_root / "data" / "processed" / "shards" / "train_tokens.bin"
    val_shard = repo_root / "data" / "processed" / "shards" / "val_tokens.bin"

    print("=" * 75)
    print("🔬 PHASE 5 CHECKPOINT RESUMPTION VERIFICATION (200 STEPS)")
    print("=" * 75)

    run_dir = repo_root / "artifacts" / "checkpoints" / "resume_verification"
    run_dir_uninterrupted = run_dir / "uninterrupted"
    run_dir_resumed = run_dir / "resumed"
    run_dir_uninterrupted.mkdir(parents=True, exist_ok=True)
    run_dir_resumed.mkdir(parents=True, exist_ok=True)

    # Base tiny model configuration
    model_cfg = ModelConfig(
        vocab_size=16384,
        max_seq_len=64,
        d_model=64,
        n_layers=2,
        n_heads=2,
        d_ff=128,
        dropout=0.0,  # Zero dropout for exact deterministic numerical assertions
        positional_encoding="rope",
        activation="swiglu",
        norm_type="rmsnorm",
        tie_embeddings=True,
        seed=42,
    )

    fixed_eval_probe = torch.randint(0, 16384, (1, 32))

    # =========================================================================
    # PART 1: UNINTERRUPTED RUN (Steps 0 -> 200, checkpointing at 100)
    # =========================================================================
    print("\n[Part 1/2] Executing Uninterrupted 200-Step Run...")
    torch.manual_seed(42)
    model_a = DecoderOnlyTransformer(model_cfg)

    train_loader_a = ResumableShardDataLoader(
        shard_path=train_shard,
        batch_size=4,
        seq_len=64,
        seed=42,
        shuffle=True,
        max_samples=200,
    )
    val_loader_a = ResumableShardDataLoader(
        shard_path=val_shard,
        batch_size=4,
        seq_len=64,
        seed=42,
        shuffle=False,
        max_samples=50,
    )

    cfg_a = TrainerConfig(
        learning_rate=1.0e-3,
        min_learning_rate=1.0e-4,
        warmup_steps=20,
        max_steps=200,
        weight_decay=0.1,
        grad_clip=1.0,
        gradient_accumulation_steps=1,
        log_interval_steps=50,
        eval_interval_steps=100,
        save_checkpoint_steps=100,
        checkpoint_dir=str(run_dir_uninterrupted),
        device="cpu",
        metric_tag="smoke",
    )

    trainer_a = Trainer(
        model=model_a,
        train_loader=train_loader_a,
        val_loader=val_loader_a,
        config=cfg_a,
        run_id="uninterrupted_run",
    )
    trainer_a.train()

    eval_a = trainer_a.evaluate(max_eval_batches=5)
    val_loss_uninterrupted = eval_a["val_loss"]

    model_a.eval()
    with torch.no_grad():
        logits_uninterrupted, _ = model_a(fixed_eval_probe)

    ckpt_step_100 = run_dir_uninterrupted / "checkpoint_step_100.pt"
    assert ckpt_step_100.exists(), f"Step 100 checkpoint missing: {ckpt_step_100}"
    print(f"  • [SMOKE / PILOT] Uninterrupted Step 200 Val Loss: {val_loss_uninterrupted:.6f}")
    print(f"  • Saved intermediate step 100 checkpoint for resumption.")

    # =========================================================================
    # PART 2: RESUMED RUN (Load Step 100 checkpoint -> Train to 200)
    # =========================================================================
    print("\n[Part 2/2] Resuming Training from Step 100 Checkpoint...")
    # Fresh initialization with different seed to prove checkpoint fully restores state
    torch.manual_seed(9999)
    model_b = DecoderOnlyTransformer(model_cfg)

    train_loader_b = ResumableShardDataLoader(
        shard_path=train_shard,
        batch_size=4,
        seq_len=64,
        seed=42,
        shuffle=True,
        max_samples=200,
    )
    val_loader_b = ResumableShardDataLoader(
        shard_path=val_shard,
        batch_size=4,
        seq_len=64,
        seed=42,
        shuffle=False,
        max_samples=50,
    )

    cfg_b = TrainerConfig(
        learning_rate=1.0e-3,
        min_learning_rate=1.0e-4,
        warmup_steps=20,
        max_steps=200,
        weight_decay=0.1,
        grad_clip=1.0,
        gradient_accumulation_steps=1,
        log_interval_steps=50,
        eval_interval_steps=100,
        save_checkpoint_steps=100,
        checkpoint_dir=str(run_dir_resumed),
        device="cpu",
        metric_tag="smoke",
    )

    trainer_b = Trainer(
        model=model_b,
        train_loader=train_loader_b,
        val_loader=val_loader_b,
        config=cfg_b,
        run_id="resumed_run",
    )

    # Restore step 100 state
    print(f"  • Loading checkpoint: {ckpt_step_100}")
    trainer_b.resume_from_checkpoint(ckpt_step_100)
    assert trainer_b.current_step == 100, f"Expected step 100, got {trainer_b.current_step}"
    print(f"  • Resumed successfully at step {trainer_b.current_step}, training to step 200...")

    trainer_b.train()

    eval_b = trainer_b.evaluate(max_eval_batches=5)
    val_loss_resumed = eval_b["val_loss"]

    model_b.eval()
    with torch.no_grad():
        logits_resumed, _ = model_b(fixed_eval_probe)

    print(f"  • [SMOKE / PILOT] Resumed Step 200 Val Loss:      {val_loss_resumed:.6f}")

    # =========================================================================
    # PART 3: NUMERICAL TOLERANCE AND REPRODUCIBILITY ASSERTIONS
    # =========================================================================
    print("\n" + "=" * 75)
    print("📊 NUMERICAL EQUIVALENCE VERIFICATION")
    print("=" * 75)

    loss_diff = abs(val_loss_uninterrupted - val_loss_resumed)
    max_logit_diff = torch.max(torch.abs(logits_uninterrupted - logits_resumed)).item()

    print(f"  • Absolute Validation Loss Difference: {loss_diff:.8f}")
    print(f"  • Maximum Logit Difference:            {max_logit_diff:.8f}")

    assert loss_diff < 1e-4, f"Resumed validation loss diverged: diff = {loss_diff}"
    assert max_logit_diff < 1e-4, f"Resumed model logits diverged: max_diff = {max_logit_diff}"

    print("  ✅ PASS: Resumed training reproduced uninterrupted run within tolerance (<1e-4).")
    print("=" * 75)
    return 0


if __name__ == "__main__":
    sys.exit(run_resume_verification())

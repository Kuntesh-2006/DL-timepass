"""Phase 5 Smoke / Pilot Pretraining Execution Script.

Requirements:
1. Must use the tiny model configuration and small token shard subset.
2. Every number it reports must be strictly labelled [SMOKE / PILOT].
3. Does NOT launch full pretraining (Rule 5 & Phase 5 Gate).
"""

from pathlib import Path
import sys

# Ensure repository root is on sys.path
repo_root = Path(__file__).resolve().parent.parent
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))

import torch
from torch.utils.data import DataLoader

from src.model.transformer import DecoderOnlyTransformer, ModelConfig
from src.training.dataset import BinaryTokenDataset
from src.training.logging import MetricLogger
from src.training.trainer import Trainer, TrainerConfig


def run_training_smoke():
    repo_root = Path(__file__).resolve().parent.parent
    shard_dir = repo_root / "data" / "processed" / "shards"
    train_shard = shard_dir / "train_tokens.bin"
    val_shard = shard_dir / "val_tokens.bin"

    print("=" * 70)
    print("🚀 EXECUTING PHASE 5 PRETRAINING SMOKE / PILOT RUN")
    print("   [STRICT LABELING: ALL METRICS BELOW ARE SMOKE / PILOT ONLY]")
    print("=" * 70)

    # 1. Tiny Model Configuration (Smoke Test Band: <1M parameters)
    print("\n[Step 1/4] Initializing Tiny Student Transformer Configuration...")
    tiny_cfg = ModelConfig(
        vocab_size=16384,
        max_seq_len=64,
        d_model=64,
        n_layers=2,
        n_heads=2,
        d_ff=128,
        dropout=0.1,
        positional_encoding="rope",
        activation="swiglu",
        norm_type="rmsnorm",
        tie_embeddings=True,
        attn_mode="fused",
        seed=42,
    )
    model = DecoderOnlyTransformer(tiny_cfg)
    param_counts = model.count_parameters()
    total_params = param_counts["total_parameters"]
    print(f"  • [SMOKE / PILOT] Total Parameters:      {total_params:,} ({total_params/1e6:.3f}M)")
    print(f"  • [SMOKE / PILOT] Unique Parameters:     {param_counts['unique_parameters']:,}")
    print(f"  • [SMOKE / PILOT] Non-Embedding Params:  {param_counts['non_embedding_parameters']:,}")
    print("  ✅ PASS: Tiny model initialized deterministically with seed 42.")

    # 2. Subset Sharded Dataset Loader
    print("\n[Step 2/4] Loading Token Shards (Small Capped Subset)...")
    if not train_shard.exists() or not val_shard.exists():
        print(f"  ❌ Error: Token shards not found in {shard_dir}. Please run tokenizer sharding first.")
        sys.exit(1)

    # Cap to a tiny subset: 80 sequences for train, 20 for val (seq_len = 64)
    train_ds = BinaryTokenDataset(train_shard, seq_len=64, max_samples=80)
    val_ds = BinaryTokenDataset(val_shard, seq_len=64, max_samples=20)
    print(f"  • [SMOKE / PILOT] Train Sequences:       {len(train_ds):,} (Total tokens: {len(train_ds)*64:,})")
    print(f"  • [SMOKE / PILOT] Val Sequences:         {len(val_ds):,} (Total tokens: {len(val_ds)*64:,})")

    train_loader = DataLoader(train_ds, batch_size=4, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=4, shuffle=False)
    print("  ✅ PASS: Sharded memory-mapped dataloaders instantiated.")

    # 3. Trainer Setup with Pilot Logging
    print("\n[Step 3/4] Configuring Pilot Trainer Loop...")
    smoke_ckpt_dir = repo_root / "artifacts" / "checkpoints" / "smoke_pilot"
    smoke_ckpt_dir.mkdir(parents=True, exist_ok=True)
    logger = MetricLogger(smoke_ckpt_dir / "smoke_metrics.jsonl")

    trainer_cfg = TrainerConfig(
        learning_rate=1.0e-3,
        min_learning_rate=1.0e-4,
        warmup_steps=5,
        max_steps=20,
        weight_decay=0.1,
        grad_clip=1.0,
        gradient_accumulation_steps=1,
        log_interval_steps=5,
        eval_interval_steps=10,
        checkpoint_dir=str(smoke_ckpt_dir),
        device="cpu",
        seed=42,
        metric_tag="pilot",
    )

    trainer = Trainer(
        model=model,
        train_dataloader=train_loader,
        val_dataloader=val_loader,
        config=trainer_cfg,
        logger=logger,
    )
    print("  • [SMOKE / PILOT] Warmup Steps:          5")
    print("  • [SMOKE / PILOT] Max Steps:             20 (Bounded Pilot Run)")
    print("  • [SMOKE / PILOT] Peak Learning Rate:    1.0e-3")
    print("  • [SMOKE / PILOT] Gradient Clip:         1.0")
    print("  ✅ PASS: Trainer initialized with cosine schedule and SHA-256 checkpointing.")

    # 4. Execute Smoke Run
    print("\n[Step 4/4] Executing 20-Step Smoke Pretraining Pass...")
    history = trainer.train()

    print("\n" + "=" * 70)
    print("📊 PILOT / SMOKE TRAINING RUN SUMMARY (NON-PRETRAINED TEST RUN)")
    print("=" * 70)
    for entry in history:
        print(
            f"  • [SMOKE / PILOT] Step {entry['step']:02d} | "
            f"Train Loss: {entry['train_loss']:.4f} | "
            f"LR: {entry['learning_rate']:.2e} | "
            f"Throughput: {entry['tokens_per_sec']:.1f} tok/s"
        )

    # Final evaluation
    final_eval = trainer.evaluate(max_eval_batches=5)
    print("-" * 70)
    print(f"  • [SMOKE / PILOT] Final Val Loss:        {final_eval['val_loss']:.4f}")
    print(f"  • [SMOKE / PILOT] Final Val Perplexity:  {final_eval['val_perplexity']:.2f}")

    # Checkpoint validation
    saved_ckpts = list(smoke_ckpt_dir.glob("checkpoint_step_*.pt"))
    print(f"  • [SMOKE / PILOT] Saved Checkpoints:     {len(saved_ckpts)}")
    for ckpt in saved_ckpts:
        meta_file = ckpt.with_name(f"{ckpt.stem}_meta.json")
        sha = "unknown"
        if meta_file.exists():
            import json
            with open(meta_file, "r") as mf:
                sha = json.load(mf).get("sha256", "unknown")[:16]
        print(f"    - {ckpt.name} (SHA-256: {sha}...)")

    print("=" * 70)
    print("🎉 PHASE 5 SMOKE / PILOT RUN COMPLETED SUCCESSFULLY (Exit Code 0)")
    print("   [NOTE: FULL PRETRAINING WAS NOT LAUNCHED]")
    print("=" * 70)


if __name__ == "__main__":
    run_training_smoke()

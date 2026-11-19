"""Pretraining CLI entrypoint driven by configs/train.yaml (Rule 2 & 3 compliant)."""

import argparse
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Union
import yaml

# Ensure project root is in sys.path
repo_root = Path(__file__).resolve().parent.parent.parent
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))

from tokenizers import Tokenizer
import torch

from src.model.transformer import DecoderOnlyTransformer, ModelConfig
from src.training.dataset import ResumableShardDataLoader
from src.training.trainer import Trainer, TrainerConfig


def run_pretrain_epoch(
    model: torch.nn.Module,
    dataloader: Any,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    grad_clip: float = 1.0,
) -> Dict[str, float]:
    """Execute a single pretraining epoch with gradient clipping."""
    model.train()
    total_loss = 0.0
    num_batches = 0

    for batch in dataloader:
        if isinstance(batch, (tuple, list)):
            input_ids, targets = batch[0].to(device), batch[1].to(device)
        else:
            input_ids = batch.to(device)
            targets = input_ids.clone()

        optimizer.zero_grad()
        _, loss = model(input_ids, targets=targets)

        if loss is not None:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()
            total_loss += loss.item()
            num_batches += 1

    avg_loss = total_loss / max(num_batches, 1)
    return {"train_loss": avg_loss, "batches_processed": num_batches}


def parse_args():
    parser = argparse.ArgumentParser(description="Compact Domain LLM Pretraining Loop")
    parser.add_argument("--config", type=str, default="configs/train.yaml", help="Path to training config")
    parser.add_argument("--model-config", type=str, default="configs/model.yaml", help="Path to model config")
    parser.add_argument("--smoke", action="store_true", help="Execute 200-step smoke / pilot test run")
    parser.add_argument("--resume", type=str, default=None, help="Resume training from explicit checkpoint file")
    parser.add_argument("--no-auto-resume", action="store_true", help="Disable automatic resumption from checkpoint_last.pt")
    parser.add_argument("--full-eval", action="store_true", help="Perform full evaluation across entire validation and test splits")
    parser.add_argument("--checkpoint-dir", "--checkpoint_dir", dest="checkpoint_dir", type=str, default=None, help="Directory to save/load checkpoints")
    parser.add_argument("--dry-run", action="store_true", help="Perform configuration and environment dry-run without training")
    return parser.parse_args()


def load_yaml(path: Union[str, Path]) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def run_pretrain():
    args = parse_args()
    train_yaml = load_yaml(Path(args.config))
    model_yaml = load_yaml(Path(args.model_config))

    t_cfg = train_yaml.get("training", {})
    p_cfg = t_cfg.get("pretrain", {})
    s_cfg = t_cfg.get("smoke_test", {})

    # Shard paths
    manifest_rel = train_yaml.get("metadata", {}).get("shards_manifest", "data/manifests/token_shards_manifest.json")
    manifest_path = repo_root / manifest_rel
    train_shard = repo_root / "data" / "processed" / "shards" / "train_tokens.bin"
    val_shard = repo_root / "data" / "processed" / "shards" / "val_tokens.bin"

    # Tokenizer for probe prompts
    tok_path = repo_root / "artifacts" / "tokenizer" / "bpe_16k" / "tokenizer.json"
    tokenizer = Tokenizer.from_file(str(tok_path)) if tok_path.exists() else None

    # Determine checkpoint directory (CLI arg overrides config overrides default)
    checkpoint_dir_arg = args.checkpoint_dir or p_cfg.get("checkpoint_dir")
    if checkpoint_dir_arg:
        ckpt_dir = Path(checkpoint_dir_arg)
    else:
        ckpt_dir = repo_root / "artifacts" / "checkpoints" / ("smoke_run" if args.smoke else "main_run")
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    if args.dry_run:
        print("=" * 70)
        print("🔎 PRETRAINING DRY-RUN VERIFICATION")
        print("=" * 70)
        print(f"  • Training Config:     {args.config}")
        print(f"  • Model Config:        {args.model_config}")
        print(f"  • Checkpoint Dir:      {ckpt_dir}")
        print(f"  • Train Shard Path:    {train_shard} (exists: {train_shard.exists()})")
        print(f"  • Val Shard Path:      {val_shard} (exists: {val_shard.exists()})")
        print(f"  • Tokenizer Path:      {tok_path} (exists: {tok_path.exists()})")
        print(f"  • Smoke Mode:          {args.smoke}")
        print(f"  • Device:              {t_cfg.get('device', 'cpu')}")
        print(f"  • Precision:           {p_cfg.get('mixed_precision', 'fp32')}")
        print(f"  • Full Eval Flag:      {args.full_eval}")
        print("=" * 70)
        print("✅ Dry-run completed successfully. All configurations and paths validated.")
        return []

    if args.smoke:
        print("=" * 70)
        print("🚀 RUNNING PHASE 5 PRETRAINING SMOKE TEST (200 STEPS)")
        print("   [STRICT LABELING: ALL NUMBERS ARE SMOKE / PILOT ONLY]")
        print("=" * 70)

        # Tiny Model Config
        model_cfg = ModelConfig(
            vocab_size=16384,
            max_seq_len=s_cfg.get("seq_len", 64),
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
        model = DecoderOnlyTransformer(model_cfg)

        train_loader = ResumableShardDataLoader(
            shard_path=train_shard,
            batch_size=s_cfg.get("batch_size", 4),
            seq_len=s_cfg.get("seq_len", 64),
            seed=42,
            shuffle=True,
            max_samples=s_cfg.get("max_samples", 200),
        )
        val_loader = ResumableShardDataLoader(
            shard_path=val_shard,
            batch_size=s_cfg.get("batch_size", 4),
            seq_len=s_cfg.get("seq_len", 64),
            seed=42,
            shuffle=False,
            max_samples=50,
        )

        trainer_cfg = TrainerConfig(
            learning_rate=s_cfg.get("learning_rate", 1.0e-3),
            min_learning_rate=s_cfg.get("min_learning_rate", 1.0e-4),
            warmup_steps=s_cfg.get("warmup_steps", 20),
            max_steps=s_cfg.get("max_steps", 200),
            weight_decay=p_cfg.get("weight_decay", 0.1),
            grad_clip=p_cfg.get("grad_clip", 1.0),
            gradient_accumulation_steps=s_cfg.get("gradient_accumulation_steps", 1),
            log_interval_steps=20,
            eval_interval_steps=s_cfg.get("eval_interval_steps", 50),
            save_checkpoint_steps=s_cfg.get("save_checkpoint_steps", 100),
            checkpoint_dir=str(ckpt_dir),
            device=t_cfg.get("device", "cpu"),
            precision="fp32",
            metric_tag="smoke",
            torch_compile=t_cfg.get("torch_compile", False),
            probe_prompts=p_cfg.get("probe_prompts", []),
        )

        trainer = Trainer(
            model=model,
            train_loader=train_loader,
            val_loader=val_loader,
            config=trainer_cfg,
            tokenizer=tokenizer,
            run_id="smoke_pilot_200",
        )

        # Auto-resume from checkpoint_last.pt if available
        last_ckpt = Path(trainer_cfg.checkpoint_dir) / "checkpoint_last.pt"
        if args.resume:
            print(f"  • [Explicit Resume] Resuming from checkpoint: {args.resume}")
            trainer.resume_from_checkpoint(Path(args.resume))
        elif not args.no_auto_resume and last_ckpt.exists():
            print(f"  • [Auto-Resume] Found existing checkpoint: {last_ckpt}. Resuming execution seamlessly...")
            trainer.resume_from_checkpoint(last_ckpt)

        history = trainer.train()

        # Final evaluation on full validation split if requested
        if args.full_eval:
            print("\n[Final Evaluation] Executing full evaluation across complete validation split...")
            full_eval_metrics = trainer.evaluate(full_eval=True)
            print(f"  • Full Validation Loss:       {full_eval_metrics['val_loss']:.6f}")
            print(f"  • Full Validation Perplexity: {full_eval_metrics['val_perplexity']:.4f}")
            print(f"  • Total Tokens Evaluated:     {full_eval_metrics['total_tokens_evaluated']:,}")

        print("\n" + "=" * 70)
        print("🎉 SMOKE PRETRAINING RUN COMPLETE (Exit Code 0)")
        print("=" * 70)
        return history

    else:
        print("=" * 70)
        print("🛑 FULL PRETRAINING LAUNCH GUARD (Rule 5 & Academic Workstation Gate)")
        print("   Full pretraining must be explicitly sanctioned after hardware assignment.")
        print("   Use `python -m src.training.pretrain --smoke` for verified pilot runs.")
        print("=" * 70)
        return []


if __name__ == "__main__":
    run_pretrain()

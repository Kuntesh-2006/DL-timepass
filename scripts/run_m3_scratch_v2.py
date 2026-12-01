"""From-scratch pretraining launcher for M3 Scratch v2 (combined corpus_v1 + corpus_v2).

Does NOT touch corpus_v1, bpe_16k, or existing checkpoints (checkpoint_m1_best.pt,
checkpoint_m2_best.pt, checkpoint_m2_agent_best.pt).
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
import torch
from tokenizers import Tokenizer

from src.model.transformer import DecoderOnlyTransformer
from src.training.dataset import ResumableShardDataLoader
from src.training.trainer import Trainer, TrainerConfig


def main():
    parser = argparse.ArgumentParser(description="M3 Scratch v2 Pretraining Launcher")
    parser.add_argument("--config", type=str, default="configs/experiments/m3_scratch_v2.yaml")
    parser.add_argument("--dry-run", action="store_true", help="Verify config, shards, and fresh init without training")
    parser.add_argument("--resume", type=str, default=None, help="Optional checkpoint inside m3_scratch_v2 to resume")
    args = parser.parse_args()

    cfg = yaml.safe_load((REPO_ROOT / args.config).read_text(encoding="utf-8"))
    d_cfg = cfg["data"]
    t_cfg = cfg["training"]
    ckpt_dir = REPO_ROOT / cfg["checkpoints"]["dir"]

    train_shard = REPO_ROOT / d_cfg["train_shard"]
    val_shard = REPO_ROOT / d_cfg["val_shard"]
    tok_path = REPO_ROOT / d_cfg["tokenizer_path"]

    train_arr = np.memmap(train_shard, dtype=np.uint16, mode="r")
    val_arr = np.memmap(val_shard, dtype=np.uint16, mode="r")
    assert len(train_arr) == d_cfg["expected_train_tokens"], f"Expected {d_cfg['expected_train_tokens']}, got {len(train_arr)}"
    assert len(val_arr) == d_cfg["expected_val_tokens"], f"Expected {d_cfg['expected_val_tokens']}, got {len(val_arr)}"

    # Fresh random initialization from scratch (zero pretrained weights loaded)
    model = DecoderOnlyTransformer.from_yaml(REPO_ROOT / cfg["model"]["config_path"])
    model.init_weights(seed=cfg.get("seed", 42))
    params = model.count_parameters()

    if args.dry_run:
        print("=== M3 SCRATCH V2 DRY-RUN VERIFICATION ===")
        print(f"Model: {cfg['model']['name']} | Params: {params['total_parameters']:,} (Non-embed: {params['non_embedding_parameters']:,})")
        print(f"Train Shard: {train_shard} ({len(train_arr):,} uint16 tokens)")
        print(f"Val Shard:   {val_shard} ({len(val_arr):,} uint16 tokens)")
        print(f"Tokenizer:   {tok_path} (exists={tok_path.exists()})")
        print(f"Ckpt Dir:    {ckpt_dir}")
        print(f"Max Steps:   {t_cfg['max_steps']} | Tokens/Step: {t_cfg['tokens_per_step']:,}")
        print("Dry-run PASSED. No training started and no checkpoints written.")
        return

    ckpt_dir.mkdir(parents=True, exist_ok=True)
    step0_path = ckpt_dir / "checkpoint_step_0.pt"
    if not step0_path.exists():
        torch.save({"model_state_dict": model.state_dict(), "step": 0, "model_config": model.config.__dict__}, step0_path)

    tokenizer = Tokenizer.from_file(str(tok_path))
    train_loader = ResumableShardDataLoader(shard_path=train_shard, batch_size=t_cfg["micro_batch_size"], seq_len=t_cfg["seq_len"], seed=cfg["seed"], shuffle=True)
    val_loader = ResumableShardDataLoader(shard_path=val_shard, batch_size=t_cfg["micro_batch_size"], seq_len=t_cfg["seq_len"], seed=cfg["seed"], shuffle=False)

    device = "cuda" if torch.cuda.is_available() else "cpu"
    trainer_cfg = TrainerConfig(
        learning_rate=t_cfg["learning_rate"],
        min_learning_rate=t_cfg["min_learning_rate"],
        warmup_steps=t_cfg["warmup_steps"],
        max_steps=t_cfg["max_steps"],
        weight_decay=t_cfg["weight_decay"],
        grad_clip=t_cfg["grad_clip"],
        gradient_accumulation_steps=t_cfg["gradient_accumulation_steps"],
        log_interval_steps=t_cfg["log_interval_steps"],
        eval_interval_steps=t_cfg["eval_interval_steps"],
        save_checkpoint_steps=t_cfg["save_checkpoint_steps"],
        checkpoint_dir=str(ckpt_dir),
        device=device,
        precision=t_cfg["mixed_precision"] if device == "cuda" else "fp32",
        metric_tag="m3_scratch_v2",
    )

    trainer = Trainer(model=model, train_loader=train_loader, val_loader=val_loader, config=trainer_cfg, tokenizer=tokenizer, run_id=cfg["run_id"])
    if args.resume:
        trainer.resume_from_checkpoint(Path(args.resume))

    # Log Step 0 initial validation loss before any optimizer step
    init_eval = trainer.evaluate(full_eval=False)
    print(f"Initial Step-0 Val Loss: {init_eval['val_loss']:.4f} | Val PPL: {init_eval['val_perplexity']:.2f}")

    trainer.train()
    final_eval = trainer.evaluate(full_eval=True)
    (ckpt_dir / "final_eval_metrics.json").write_text(json.dumps(final_eval, indent=2), encoding="utf-8")
    print(f"Final Full Val Loss: {final_eval['val_loss']:.4f} | Final Val PPL: {final_eval['val_perplexity']:.2f}")


if __name__ == "__main__":
    main()

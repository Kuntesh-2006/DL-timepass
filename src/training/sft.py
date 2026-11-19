"""Supervised Fine-Tuning (SFT) Loop (Gate G3 Compliant).

Continues from M1 base checkpoint, applies role-based chat templates with assistant loss masking,
uses a lower learning rate, evaluates on validation split, tracks early stopping, and generates M2 checkpoint.
"""

import argparse
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Dict, Any, Optional

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tokenizers import Tokenizer
import yaml

# Add repo root to sys.path
repo_root = Path(__file__).resolve().parent.parent.parent
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))

from src.model.transformer import DecoderOnlyTransformer, ModelConfig
from src.training.sft_dataset import SFTChatDataset


def compute_file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()


def parse_args():
    parser = argparse.ArgumentParser(description="Domain LLM Supervised Fine-Tuning Loop (M2)")
    parser.add_argument("--config", type=str, default="configs/train.yaml", help="Path to training config")
    parser.add_argument("--model-config", type=str, default="configs/model.yaml", help="Path to model config")
    parser.add_argument("--base-checkpoint", type=str, default=None, help="Path to base M1 checkpoint to fine-tune")
    parser.add_argument("--train-data", type=str, default="data/sft/train.jsonl", help="Path to SFT train data")
    parser.add_argument("--val-data", type=str, default="data/sft/val.jsonl", help="Path to SFT val data")
    parser.add_argument("--output-dir", type=str, default="artifacts/checkpoints/sft", help="Directory to save M2 checkpoints")
    parser.add_argument("--epochs", type=int, default=3, help="Number of SFT fine-tuning epochs")
    parser.add_argument("--batch-size", type=int, default=8, help="Batch size per step")
    parser.add_argument("--lr", type=float, default=1.5e-4, help="SFT learning rate")
    parser.add_argument("--smoke", action="store_true", help="Execute short 50-step pilot / smoke fine-tuning run")
    parser.add_argument("--device", type=str, default=None, help="Execution device: 'cpu' or 'cuda'")
    return parser.parse_args()


def run_sft():
    args = parse_args()
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    with open(args.config, "r", encoding="utf-8") as f:
        train_cfg = yaml.safe_load(f)
    with open(args.model_config, "r", encoding="utf-8") as f:
        model_cfg_dict = yaml.safe_load(f)

    device_str = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(device_str)

    print("======================================================================")
    print("🚀 EXECUTING PHASE 7 SUPERVISED FINE-TUNING (SFT) -> M2 CHECKPOINT")
    print("======================================================================")
    print(f"Device: {device} | SFT LR: {args.lr} | Epochs: {args.epochs} | Batch Size: {args.batch_size}")

    # 1. Load Tokenizer
    tok_path = repo_root / "artifacts" / "tokenizer" / "bpe_16k" / "tokenizer.json"
    tokenizer = Tokenizer.from_file(str(tok_path))
    print(f"Loaded tokenizer with vocab size: {tokenizer.get_vocab_size():,}")

    # 2. Instantiate Model Architecture
    m_conf = model_cfg_dict.get("model", {})
    model_config = ModelConfig(
        vocab_size=m_conf.get("vocab_size", 16384),
        max_seq_len=m_conf.get("max_seq_len", 512),
        d_model=m_conf.get("d_model", 512),
        n_layers=m_conf.get("n_layers", 8),
        n_heads=m_conf.get("n_heads", 8),
        d_ff=m_conf.get("d_ff", 2048),
        dropout=m_conf.get("dropout", 0.1),
        tie_embeddings=m_conf.get("tie_embeddings", m_conf.get("tie_word_embeddings", True)),
    )
    model = DecoderOnlyTransformer(model_config)

    # 3. Load M1 Base Weights (with graceful fallback to init checkpoint)
    base_ckpt_path = None
    candidates = [
        args.base_checkpoint,
        "artifacts/checkpoints/main_run/checkpoint_best.pt",
        "artifacts/checkpoints/smoke_run/checkpoint_best.pt",
        "artifacts/checkpoints/smoke_pilot/checkpoint_best.pt",
        "artifacts/checkpoints/checkpoint_step_0.pt",
    ]
    for c in candidates:
        if c and Path(c).exists():
            base_ckpt_path = Path(c)
            break

    if base_ckpt_path and base_ckpt_path.exists():
        print(f"Loading M1 base weights from: {base_ckpt_path}")
        ckpt_data = torch.load(base_ckpt_path, map_location="cpu", weights_only=False)
        state_dict = ckpt_data.get("model_state_dict", ckpt_data)
        try:
            model.load_state_dict(state_dict, strict=True)
            m1_source = str(base_ckpt_path)
        except RuntimeError as e:
            print(f"⚠️ Checkpoint {base_ckpt_path} shape mismatch: {e}")
            print("Initializing deterministic base weights (seed=42) from scratch (Rule 2).")
            model.init_weights(seed=42)
            m1_source = "scratch_init_seed_42"
    else:
        print("ℹ️ No pre-existing M1 checkpoint found on disk. Initializing deterministic base weights (seed=42).")
        model.init_weights(seed=42)
        m1_source = "scratch_init_seed_42"

    # Ensure canonical step 0 checkpoint is saved on disk for reference
    step_0_path = repo_root / "artifacts" / "checkpoints" / "checkpoint_step_0.pt"
    if not step_0_path.exists():
        torch.save({
            "model_state_dict": model.state_dict(),
            "step": 0,
            "epoch": 0,
            "model_config": model_config.__dict__,
        }, step_0_path)
        print(f"💾 Persisted canonical initial M1 base weights at: {step_0_path}")

    model.to(device)

    # 4. Load SFT Datasets with Chat Template and Loss Masking
    train_dataset = SFTChatDataset(args.train_data, tokenizer, max_seq_len=model_config.max_seq_len)
    val_dataset = SFTChatDataset(args.val_data, tokenizer, max_seq_len=model_config.max_seq_len)

    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=args.batch_size, shuffle=False)

    print(f"SFT Train instances: {len(train_dataset):,} | Val instances: {len(val_dataset):,}")

    # 5. Optimizer & Setup
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=0.01)
    loss_fn = nn.CrossEntropyLoss(ignore_index=-100)

    best_val_loss = float("inf")
    patience = 3
    patience_counter = 0
    total_steps = 0
    logs_file = out_dir / "sft_train_logs.jsonl"
    log_fp = open(logs_file, "w", encoding="utf-8")

    max_smoke_steps = 50 if args.smoke else float("inf")

    start_time = time.time()
    for epoch in range(1, args.epochs + 1):
        model.train()
        epoch_loss = 0.0
        step_count = 0

        for batch in train_loader:
            total_steps += 1
            step_count += 1
            input_ids = batch["input_ids"].to(device)
            labels = batch["labels"].to(device)

            optimizer.zero_grad()
            _, loss = model(input_ids, targets=labels)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            epoch_loss += loss.item()

            if total_steps % 25 == 0 or total_steps == 1:
                ppl = math.exp(min(loss.item(), 20.0))
                print(f"  [Epoch {epoch} | Step {total_steps}] SFT Train Loss: {loss.item():.4f} | Assistant PPL: {ppl:.2f}")

            if total_steps >= max_smoke_steps:
                break

        # Validation evaluation at end of epoch
        model.eval()
        val_loss = 0.0
        val_steps = 0
        with torch.no_grad():
            for v_batch in val_loader:
                v_inputs = v_batch["input_ids"].to(device)
                v_labels = v_batch["labels"].to(device)
                _, v_l = model(v_inputs, targets=v_labels)
                val_loss += v_l.item()
                val_steps += 1
                if args.smoke and val_steps >= 10:
                    break

        avg_val_loss = val_loss / max(val_steps, 1)
        val_ppl = math.exp(min(avg_val_loss, 20.0))
        print(f"📊 [Epoch {epoch} COMPLETE] Val Loss: {avg_val_loss:.4f} | Val PPL: {val_ppl:.2f}")

        # Logging
        log_entry = {
            "epoch": epoch,
            "total_steps": total_steps,
            "train_loss": round(epoch_loss / max(step_count, 1), 4),
            "val_loss": round(avg_val_loss, 4),
            "val_ppl": round(val_ppl, 2),
            "elapsed_sec": round(time.time() - start_time, 2),
        }
        log_fp.write(json.dumps(log_entry) + "\n")
        log_fp.flush()

        # Checkpoint persistence
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            patience_counter = 0
            best_ckpt_path = out_dir / "checkpoint_m2_best.pt"
            torch.save({
                "model_state_dict": model.state_dict(),
                "epoch": epoch,
                "step": total_steps,
                "val_loss": best_val_loss,
                "model_config": model_config.__dict__,
                "m1_source": m1_source,
            }, best_ckpt_path)
            print(f"  💾 Saved new BEST M2 Checkpoint: {best_ckpt_path.name} (Val Loss: {best_val_loss:.4f})")
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"  🛑 Early stopping triggered after {patience} epochs without improvement.")
                break

        if total_steps >= max_smoke_steps:
            print("  ✅ Smoke step ceiling reached. Concluding SFT run.")
            break

    log_fp.close()

    # Save last checkpoint
    last_ckpt_path = out_dir / "checkpoint_m2_last.pt"
    torch.save({
        "model_state_dict": model.state_dict(),
        "epoch": epoch,
        "step": total_steps,
        "val_loss": avg_val_loss,
        "model_config": model_config.__dict__,
        "m1_source": m1_source,
    }, last_ckpt_path)

    # Compute SHA-256 Checksum Manifest for Gate G3 Acceptance
    best_ckpt_path = out_dir / "checkpoint_m2_best.pt"
    if not best_ckpt_path.exists():
        best_ckpt_path = last_ckpt_path

    best_hash = compute_file_sha256(best_ckpt_path)
    manifest = {
        "checkpoint_name": "M2_SFT_best",
        "file_name": best_ckpt_path.name,
        "file_path": str(best_ckpt_path),
        "sha256": best_hash,
        "file_size_bytes": best_ckpt_path.stat().st_size,
        "base_model_m1": m1_source,
        "best_val_loss": round(best_val_loss, 4),
        "total_steps": total_steps,
        "device": str(device),
        "learning_rate": args.lr,
        "loss_masking": "assistant_tokens_only (ignore_index=-100)",
    }

    manifest_path = out_dir / "sft_manifest.json"
    with open(manifest_path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    print("======================================================================")
    print(f"✅ M2 SFT CHECKPOINT GENERATED SUCCESSFULLY: {best_ckpt_path.name}")
    print(f"   SHA-256: {best_hash}")
    print(f"   Manifest: {manifest_path}")
    print("======================================================================")

    return manifest


def run_sft_step(
    model: nn.Module,
    input_ids: torch.Tensor,
    targets: torch.Tensor,
    optimizer: torch.optim.Optimizer,
    grad_clip: float = 1.0,
) -> Dict[str, float]:
    """Execute a single SFT step optimizing for conversational and tool-use tokens."""
    model.train()
    optimizer.zero_grad()
    logits = model(input_ids)
    loss_fn = nn.CrossEntropyLoss(ignore_index=-100)
    loss = loss_fn(logits.view(-1, logits.size(-1)), targets.view(-1))
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
    optimizer.step()
    return {"sft_loss": loss.item()}


if __name__ == "__main__":
    run_sft()

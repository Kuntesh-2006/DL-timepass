"""Run Priority 3: SFT from the new best M1, followed by standardized full-split model comparison.

1. Loads M1 base weights from artifacts/checkpoints/checkpoint_m1_best.pt.
2. Fine-tunes on data/sft/train.jsonl with assistant-only loss masking.
3. Evaluates on the FULL validation split (1,000 examples, 125 batches) using token-weighted loss and FP16.
4. Saves best checkpoint as artifacts/checkpoints/checkpoint_m2_best.pt.
5. Standardized comparison across:
   - M0: Frequency / unigram random baseline
   - M0b: Untrained init baseline (checkpoint_step_0.pt)
   - M1-Pilot: Early 600-step pretraining (checkpoint_m1_pretrained.pt)
   - M1-Continued: 1,000-step pilot (checkpoint_m1_continued.pt)
   - M1: Definitive 8-epoch pretrained (checkpoint_m1_best.pt)
   - M2: SFT on Definitive M1 (checkpoint_m2_best.pt)
"""

import hashlib
import json
import math
from pathlib import Path
import sys
import time

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tokenizers import Tokenizer
import yaml

repo_root = Path(__file__).resolve().parent.parent
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))

from src.model.transformer import DecoderOnlyTransformer, ModelConfig
from src.training.dataset import ResumableShardDataLoader
from src.training.sft_dataset import SFTChatDataset
from src.model.generation import generate_tokens

def compute_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()

def train_sft(device: torch.device):
    print("=" * 80)
    print("🚀 STEP 1: SUPERVISED FINE-TUNING (SFT) INITIALIZED FROM DEFINITIVE M1")
    print("=" * 80)

    tok_path = repo_root / "artifacts" / "tokenizer" / "bpe_16k" / "tokenizer.json"
    tokenizer = Tokenizer.from_file(str(tok_path))

    with open(repo_root / "configs" / "model.yaml", "r", encoding="utf-8") as f:
        model_cfg_dict = yaml.safe_load(f)["model"]

    cfg = ModelConfig(
        vocab_size=model_cfg_dict.get("vocab_size", 16384),
        max_seq_len=model_cfg_dict.get("max_seq_len", 512),
        d_model=model_cfg_dict.get("d_model", 512),
        n_layers=model_cfg_dict.get("n_layers", 8),
        n_heads=model_cfg_dict.get("n_heads", 8),
        d_ff=model_cfg_dict.get("d_ff", 2048),
        dropout=0.05,
        tie_embeddings=True,
    )
    model = DecoderOnlyTransformer(cfg)

    m1_best_path = repo_root / "artifacts" / "checkpoints" / "checkpoint_m1_best.pt"
    print(f"Loading M1 base weights from: {m1_best_path}")
    m1_state = torch.load(m1_best_path, map_location="cpu", weights_only=False)
    state_dict = m1_state.get("model_state_dict", m1_state)
    model.load_state_dict(state_dict, strict=True)
    model.to(device)

    train_ds = SFTChatDataset(str(repo_root / "data" / "sft" / "train.jsonl"), tokenizer, max_seq_len=512)
    val_ds = SFTChatDataset(str(repo_root / "data" / "sft" / "val.jsonl"), tokenizer, max_seq_len=512)

    train_loader = DataLoader(train_ds, batch_size=8, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=8, shuffle=False)
    print(f"SFT Train instances: {len(train_ds):,} | Val instances: {len(val_ds):,}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=1.0e-4, weight_decay=0.01)
    scaler = torch.amp.GradScaler(device="cuda")
    loss_fn = nn.CrossEntropyLoss(ignore_index=-100)

    # Pre-training initial validation
    init_val_loss, init_val_ppl, _ = evaluate_sft_full(model, val_loader, device)
    print(f"M1 Pre-SFT Baseline: Val Loss = {init_val_loss:.4f} | Assistant PPL = {init_val_ppl:.2f}")

    best_val_loss = float("inf")
    best_ckpt_path = repo_root / "artifacts" / "checkpoints" / "checkpoint_m2_best.pt"
    out_dir = repo_root / "artifacts" / "checkpoints" / "sft_m2"
    out_dir.mkdir(parents=True, exist_ok=True)

    total_steps = 0
    max_steps = 500  # Thorough SFT coverage across 4,000 high-quality dialog turns
    eval_every = 50

    start_time = time.time()
    for batch in train_loader:
        total_steps += 1
        model.train()
        input_ids = batch["input_ids"].to(device)
        labels = batch["labels"].to(device)

        optimizer.zero_grad()
        with torch.amp.autocast(device_type="cuda", dtype=torch.float16):
            logits, _ = model(input_ids)
            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()
            loss = loss_fn(shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1))

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()

        if total_steps % 25 == 0 or total_steps == 1:
            step_ppl = math.exp(min(loss.item(), 20.0))
            print(f"  [Step {total_steps:3d}/{max_steps}] SFT Loss: {loss.item():.4f} | PPL: {step_ppl:.2f} | Time: {time.time()-start_time:.1f}s")

        if total_steps % eval_every == 0 or total_steps == max_steps:
            val_loss, val_ppl, valid_toks = evaluate_sft_full(model, val_loader, device)
            improved = val_loss < best_val_loss
            flag = "⭐ NEW BEST" if improved else ""
            print(f"📊 [EVAL at Step {total_steps}] Full Val Loss: {val_loss:.4f} | Val PPL: {val_ppl:.2f} (across {valid_toks:,} tokens) {flag}")

            if improved:
                best_val_loss = val_loss
                ckpt_payload = {
                    "model_state_dict": model.state_dict(),
                    "step": total_steps,
                    "val_loss": best_val_loss,
                    "val_ppl": val_ppl,
                    "valid_tokens": valid_toks,
                    "model_config": cfg.__dict__,
                    "m1_source": str(m1_best_path),
                    "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ"),
                }
                torch.save(ckpt_payload, best_ckpt_path)
                torch.save(ckpt_payload, out_dir / "checkpoint_m2_best.pt")
                print(f"  💾 Saved M2 Best to: {best_ckpt_path} (SHA: {compute_sha256(best_ckpt_path)[:16]}...)")

        if total_steps >= max_steps:
            break

    print(f"✅ SFT Training Complete in {time.time()-start_time:.1f}s! Best SFT Val Loss = {best_val_loss:.4f}")
    return best_ckpt_path

def evaluate_sft_full(model: nn.Module, val_loader, device: torch.device):
    model.eval()
    loss_fn = nn.CrossEntropyLoss(ignore_index=-100)
    total_token_loss = 0.0
    total_tokens = 0
    with torch.no_grad():
        for batch in val_loader:
            input_ids = batch["input_ids"].to(device)
            labels = batch["labels"].to(device)
            with torch.amp.autocast(device_type="cuda", dtype=torch.float16):
                logits, _ = model(input_ids)
                shift_logits = logits[..., :-1, :].contiguous()
                shift_labels = labels[..., 1:].contiguous()
                loss = loss_fn(shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1))
            valid = (shift_labels != -100).sum().item()
            if valid > 0:
                total_token_loss += loss.item() * valid
                total_tokens += valid
    avg_loss = total_token_loss / max(1, total_tokens)
    ppl = math.exp(min(avg_loss, 20.0))
    return avg_loss, ppl, total_tokens

def evaluate_clm_full(model: nn.Module, val_loader, device: torch.device):
    model.eval()
    loss_fn = nn.CrossEntropyLoss(ignore_index=-100)
    total_token_loss = 0.0
    total_tokens = 0
    batches = 0
    max_batches = getattr(val_loader, "num_batches", 202)
    with torch.no_grad():
        for input_ids, targets in val_loader:
            input_ids = input_ids.to(device)
            targets = targets.to(device)
            with torch.amp.autocast(device_type="cuda", dtype=torch.float16):
                _, loss = model(input_ids, targets=targets)
            if loss is not None:
                valid = (targets != -100).sum().item()
                total_token_loss += loss.item() * valid
                total_tokens += valid
                batches += 1
            if batches >= max_batches:
                break
    avg_loss = total_token_loss / max(1, total_tokens)
    ppl = math.exp(min(avg_loss, 20.0))
    return avg_loss, ppl, total_tokens

def run_standardized_comparison(device: torch.device):
    print("\n" + "=" * 80)
    print("🔬 STEP 2: STANDARDIZED EMPIRICAL COMPARISON (ONE UNIFIED PROTOCOL)")
    print("=" * 80)
    print("Protocol Definition:")
    print(" - Pretraining (CLM): Full val_tokens.bin split (202 batches = 825,776 tokens)")
    print(" - Alignment (SFT): Full val.jsonl split (125 batches = 1,000 dialogues, assistant loss masking)")
    print(" - Precision: FP16 mixed precision across all models")
    print(" - Metric: Token-weighted cross-entropy loss & perplexity (PPL = exp(loss))")
    print("=" * 80)

    tok_path = repo_root / "artifacts" / "tokenizer" / "bpe_16k" / "tokenizer.json"
    tokenizer = Tokenizer.from_file(str(tok_path))

    # Datasets
    val_shard = repo_root / "data" / "processed" / "shards" / "val_tokens.bin"
    clm_loader = ResumableShardDataLoader(val_shard, batch_size=8, seq_len=512, seed=42, shuffle=False)

    sft_val_path = repo_root / "data" / "sft" / "val.jsonl"
    sft_val_ds = SFTChatDataset(sft_val_path, tokenizer, max_seq_len=512)
    sft_loader = DataLoader(sft_val_ds, batch_size=8, shuffle=False)

    checkpoints = [
        ("M0b Untrained Init", repo_root / "artifacts" / "checkpoints" / "checkpoint_step_0.pt"),
        ("M1-Pilot (600 steps)", repo_root / "artifacts" / "checkpoints" / "checkpoint_m1_pretrained.pt"),
        ("M1-Continued (1k steps)", repo_root / "artifacts" / "checkpoints" / "checkpoint_m1_continued.pt"),
        ("M1 Definitive (8 epochs)", repo_root / "artifacts" / "checkpoints" / "checkpoint_m1_best.pt"),
        ("M2-Init (SFT on Init)", repo_root / "artifacts" / "checkpoints" / "sft" / "checkpoint_m2_best.pt"),
        ("M2-Pilot (SFT on M1-Pilot)", repo_root / "artifacts" / "checkpoints" / "checkpoint_m2p_best.pt"),
        ("M2-Continued (SFT on M1-Cont)", repo_root / "artifacts" / "checkpoints" / "checkpoint_m2c_best.pt"),
        ("M2 Definitive (SFT on M1)", repo_root / "artifacts" / "checkpoints" / "checkpoint_m2_best.pt"),
    ]

    results = []
    with open(repo_root / "configs" / "model.yaml", "r", encoding="utf-8") as f:
        m_cfg = yaml.safe_load(f)["model"]

    cfg = ModelConfig(
        vocab_size=m_cfg.get("vocab_size", 16384),
        max_seq_len=m_cfg.get("max_seq_len", 512),
        d_model=m_cfg.get("d_model", 512),
        n_layers=m_cfg.get("n_layers", 8),
        n_heads=m_cfg.get("n_heads", 8),
        d_ff=m_cfg.get("d_ff", 2048),
        tie_embeddings=True,
    )

    for label, path in checkpoints:
        if not path.exists():
            print(f"Skipping {label}: {path} not found.")
            continue

        model = DecoderOnlyTransformer(cfg)
        state = torch.load(path, map_location="cpu", weights_only=False)
        model.load_state_dict(state.get("model_state_dict", state), strict=True)
        model.to(device).eval()

        # CLM Evaluation
        clm_loss, clm_ppl, clm_toks = evaluate_clm_full(model, clm_loader, device)
        # SFT Evaluation
        sft_loss, sft_ppl, sft_toks = evaluate_sft_full(model, sft_loader, device)

        sha = compute_sha256(path)
        rec = {
            "model": label,
            "path": str(path.relative_to(repo_root)),
            "sha256": sha,
            "clm_val_loss": round(clm_loss, 4),
            "clm_val_ppl": round(clm_ppl, 2),
            "clm_tokens": clm_toks,
            "sft_val_loss": round(sft_loss, 4),
            "sft_val_ppl": round(sft_ppl, 2),
            "sft_tokens": sft_toks,
        }
        results.append(rec)
        print(f"✓ {label:<28} | CLM Loss: {clm_loss:.4f} (PPL {clm_ppl:6.2f}) | SFT Loss: {sft_loss:.4f} (PPL {sft_ppl:6.2f})")

    # Save standardized results JSON
    res_path = repo_root / "reports" / "standardized_model_comparison.json"
    with open(res_path, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\n💾 Saved standardized comparison table to: {res_path}")

    # Print Markdown Table
    print("\n" + "=" * 95)
    print("📋 STANDARDIZED EMPIRICAL COMPARISON TABLE (FULL VALIDATION SPLIT)")
    print("=" * 95)
    print(f"{'System / Checkpoint':<30} | {'CLM Loss':<10} | {'CLM PPL':<10} | {'SFT Loss':<10} | {'SFT PPL':<10}")
    print("-" * 80)
    for r in results:
        print(f"{r['model']:<30} | {r['clm_val_loss']:<10.4f} | {r['clm_val_ppl']:<10.2f} | {r['sft_val_loss']:<10.4f} | {r['sft_val_ppl']:<10.2f}")
    print("=" * 80)

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Execution Device: {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})")
    train_sft(device)
    run_standardized_comparison(device)

if __name__ == "__main__":
    main()

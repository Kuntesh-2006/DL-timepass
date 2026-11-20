"""Rigorously compare M1, M1-P, M1-C, M2, M2-P, and M2-C under strictly identical protocols."""

import json
import math
import sys
import time
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tokenizers import Tokenizer

repo_root = Path(__file__).resolve().parent.parent
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))

from src.model.transformer import DecoderOnlyTransformer, ModelConfig
from src.training.dataset import ResumableShardDataLoader
from src.training.sft_dataset import SFTChatDataset
from src.model.generation import generate_tokens
from src.eval.metrics import compute_token_f1

def load_checkpoint_model(ckpt_path: Path, device: torch.device):
    state = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    m_dict = state.get("model_state_dict", state)
    cfg_dict = state.get("model_config", {
        "vocab_size": 16384,
        "max_seq_len": 512,
        "d_model": 512,
        "n_layers": 8,
        "n_heads": 8,
        "d_ff": 2048,
        "positional_encoding": "rope",
        "activation": "swiglu",
        "norm_type": "rmsnorm",
        "tie_embeddings": True,
        "attn_mode": "fused",
    })
    cfg = ModelConfig(**{k: v for k, v in cfg_dict.items() if k in ModelConfig.__dataclass_fields__})
    model = DecoderOnlyTransformer(cfg)
    model.load_state_dict(m_dict, strict=True)
    return model.to(device).eval()

def evaluate_clm_split(model: nn.Module, val_loader, device: torch.device, max_batches: int = 50):
    model.eval()
    total_token_loss = 0.0
    total_tokens = 0
    batches = 0
    with torch.no_grad():
        for input_ids, targets in val_loader:
            input_ids = input_ids.to(device)
            targets = targets.to(device)
            with torch.amp.autocast(device_type="cuda", dtype=torch.float16):
                _, loss = model(input_ids, targets=targets)
            if loss is not None:
                valid_tokens = (targets[:, 1:] != -100).sum().item()
                total_token_loss += loss.item() * valid_tokens
                total_tokens += valid_tokens
                batches += 1
            if batches >= max_batches:
                break
    avg_loss = total_token_loss / max(1, total_tokens)
    ppl = math.exp(min(avg_loss, 20.0))
    return avg_loss, ppl, total_tokens

def evaluate_sft_split(model: nn.Module, sft_val_loader, device: torch.device, max_batches: int = 50):
    model.eval()
    loss_fn = nn.CrossEntropyLoss(ignore_index=-100)
    total_loss = 0.0
    total_tokens = 0
    batches = 0
    with torch.no_grad():
        for batch in sft_val_loader:
            input_ids = batch["input_ids"].to(device)
            labels = batch["labels"].to(device)
            with torch.amp.autocast(device_type="cuda", dtype=torch.float16):
                logits, _ = model(input_ids)
                shift_logits = logits[..., :-1, :].contiguous()
                shift_labels = labels[..., 1:].contiguous()
                loss = loss_fn(shift_logits.view(-1, shift_logits.size(-1)), shift_labels.view(-1))
            valid = (shift_labels != -100).sum().item()
            if valid > 0:
                total_loss += loss.item() * valid
                total_tokens += valid
                batches += 1
            if batches >= max_batches:
                break
    avg_loss = total_loss / max(1, total_tokens)
    ppl = math.exp(min(avg_loss, 20.0))
    return avg_loss, ppl, total_tokens

def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    tok_path = repo_root / "artifacts" / "tokenizer" / "bpe_16k" / "tokenizer.json"
    tokenizer = Tokenizer.from_file(str(tok_path))

    # 1. Prepare CLM Val Loader
    val_shard = repo_root / "data" / "processed" / "shards" / "val_tokens.bin"
    clm_loader = ResumableShardDataLoader(val_shard, batch_size=8, seq_len=512, seed=42, shuffle=False)

    # 2. Prepare SFT Val Loader
    sft_val_path = repo_root / "data" / "sft" / "val.jsonl"
    sft_val_ds = SFTChatDataset(sft_val_path, tokenizer, max_seq_len=512)
    sft_loader = DataLoader(sft_val_ds, batch_size=8, shuffle=False)

    checkpoints = {
        "M1 (Init Baseline)": repo_root / "artifacts" / "checkpoints" / "checkpoint_step_0.pt",
        "M1-P (Pretrain 600s)": repo_root / "artifacts" / "checkpoints" / "checkpoint_m1_pretrained.pt",
        "M1-C (Pretrain 1000s)": repo_root / "artifacts" / "checkpoints" / "checkpoint_m1_continued.pt",
        "M2 (SFT on Init)": repo_root / "artifacts" / "checkpoints" / "sft" / "checkpoint_m2_best.pt",
        "M2-P (SFT on M1-P)": repo_root / "artifacts" / "checkpoints" / "checkpoint_m2p_best.pt",
        "M2-C (SFT on M1-C)": repo_root / "artifacts" / "checkpoints" / "checkpoint_m2c_best.pt",
    }

    test_prompts = [
        ("Supervised learning algorithms optimize", "parameters to minimize a loss function on labeled data"),
        ("The gradient of cross-entropy loss with respect to", "the predicted logits represents prediction error"),
        ("Regularization techniques such as weight decay", "penalize large model weights to prevent overfitting"),
        ("In support vector machines, the margin is defined as", "the distance between the decision hyperplane and closest samples"),
    ]

    print("=" * 95)
    print("🔬 RIGOROUS STANDARDIZED EMPIRICAL EVALUATION ACROSS ALL STUDENT CHECKPOINTS")
    print("=" * 95)

    results = []
    for name, path in checkpoints.items():
        if not path.exists():
            print(f"Skipping {name}: not found at {path}")
            continue

        model = load_checkpoint_model(path, device)

        # Protocol A: CLM Next-Token Evaluation
        clm_loss, clm_ppl, clm_tok = evaluate_clm_split(model, clm_loader, device, max_batches=50)

        # Protocol B: SFT Assistant-Masked Evaluation
        sft_loss, sft_ppl, sft_tok = evaluate_sft_split(model, sft_loader, device, max_batches=50)

        # Protocol C: Domain Generation & Token F1
        f1_scores = []
        for p, ref in test_prompts:
            enc = tokenizer.encode(p)
            inp = torch.tensor([enc.ids], dtype=torch.long, device=device)
            with torch.no_grad():
                out = generate_tokens(model, inp, max_new_tokens=25, temperature=0.0, eos_token_id=2)
            gen_toks = out[0, inp.shape[1]:].tolist()
            text = tokenizer.decode(gen_toks).strip()
            f1_scores.append(compute_token_f1(text, ref))
        mean_f1 = sum(f1_scores) / len(f1_scores)

        results.append({
            "name": name,
            "clm_loss": clm_loss,
            "clm_ppl": clm_ppl,
            "sft_loss": sft_loss,
            "sft_ppl": sft_ppl,
            "token_f1": mean_f1,
        })
        print(f"[{name}] CLM Loss: {clm_loss:.4f} (PPL: {clm_ppl:.2f}) | SFT Loss: {sft_loss:.4f} (PPL: {sft_ppl:.2f}) | F1: {mean_f1:.4f}")

    print("\n" + "=" * 95)
    print("📊 STANDARDIZED FAIR COMPARISON TABLE")
    print("=" * 95)
    print(f"{'Model Stage':<22} | {'CLM CE Loss':<12} | {'CLM PPL (Text)':<16} | {'SFT CE Loss':<12} | {'SFT PPL (Chat)':<16} | {'Token F1':<8}")
    print("-" * 95)
    for r in results:
        print(f"{r['name']:<22} | {r['clm_loss']:<12.4f} | {r['clm_ppl']:<16.2f} | {r['sft_loss']:<12.4f} | {r['sft_ppl']:<16.2f} | {r['token_f1']:<8.4f}")
    print("=" * 95)
    print("Note: CLM PPL is evaluated on continuous domain textbook streams (all tokens).")
    print("      SFT PPL is evaluated strictly on assistant target responses (prompt masked with -100).")
    print("      These metrics assess orthogonal capabilities and must not be conflated.")

if __name__ == "__main__":
    main()

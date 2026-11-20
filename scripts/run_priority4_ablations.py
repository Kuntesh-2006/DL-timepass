"""Execute Compulsory Pretraining Ablation Experiments P1-P4 and Control Seeds.

Follows docs/pretraining_plan.md & AGENTS.md:
- P1: General-Only (WikiText-103) vs Mixed Corpus Control
- P2: Model Capacity Scaling (Compact 25M vs Standard 42M Control)
- P3: Tokenizer Vocab Size (16k Control vs 24k Extended with bits-per-byte)
- P4: Context Window Scaling (Short Context 256 vs 512 Control)
- Control Multi-Seed Replications (Seeds 42, 43, 44)

Reports for each run:
- domain_val_loss (evaluated on domain-only validation split)
- general_val_loss (evaluated on general-only validation split)
- val_loss, val_ppl, val_bpb (bits-per-byte)
- tokens_per_sec, step_time_ms, peak_mem_mb, checkpoint_hash
Writes exact real metrics into reports/experiments.csv.
"""

import argparse
import csv
import hashlib
import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Dict, Any, Tuple

import torch
import torch.nn as nn
from tokenizers import Tokenizer
import yaml

repo_root = Path(__file__).resolve().parent.parent
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))

from src.model.transformer import DecoderOnlyTransformer, ModelConfig
from src.training.dataset import ResumableShardDataLoader

def compute_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest()

def evaluate_split(model: nn.Module, shard_path: Path, device: torch.device, seq_len: int = 512, max_batches: int = 50) -> Tuple[float, int]:
    model.eval()
    loader = ResumableShardDataLoader(shard_path, batch_size=8, seq_len=seq_len, seed=42, shuffle=False)
    total_token_loss = 0.0
    total_tokens = 0
    batches = 0
    max_b = min(max_batches, getattr(loader, "num_batches", max_batches))
    with torch.no_grad():
        for input_ids, targets in loader:
            input_ids = input_ids.to(device)
            targets = targets.to(device)
            with torch.amp.autocast(device_type="cuda", dtype=torch.float16):
                _, loss = model(input_ids, targets=targets)
            if loss is not None:
                valid = (targets != -100).sum().item()
                total_token_loss += loss.item() * valid
                total_tokens += valid
                batches += 1
            if batches >= max_b:
                break
    avg_loss = total_token_loss / max(1, total_tokens)
    return avg_loss, total_tokens

def run_single_ablation(
    exp_id: str,
    run_name: str,
    hypothesis: str,
    arch_name: str,
    vocab_size: int,
    context_len: int,
    data_stream: str,
    train_shard: Path,
    val_shard: Path,
    dom_val_shard: Path,
    gen_val_shard: Path,
    target_tokens: int,
    seed: int,
    lr: float,
    d_model: int = 512,
    n_layers: int = 8,
    n_heads: int = 8,
    d_ff: int = 2048,
    device: torch.device = torch.device("cuda"),
) -> Dict[str, Any]:
    print("\n" + "=" * 80)
    print(f"🚀 EXECUTING EXPERIMENT [{exp_id}]: {run_name}")
    print(f"   Architecture: {arch_name} (d={d_model}, L={n_layers}, H={n_heads}, ctx={context_len})")
    print(f"   Vocab Size: {vocab_size} | Stream: {data_stream} | Target Budget: {target_tokens:,} tokens | Seed: {seed}")
    print("=" * 80)

    # Set seeds
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

    cfg = ModelConfig(
        vocab_size=vocab_size,
        max_seq_len=context_len,
        d_model=d_model,
        n_layers=n_layers,
        n_heads=n_heads,
        d_ff=d_ff,
        dropout=0.1,
        tie_embeddings=True,
    )
    model = DecoderOnlyTransformer(cfg)
    model.init_weights(seed=seed)
    model.to(device)

    # Batch config: adjust micro-batch if context length is 256 vs 512
    micro_batch = 16 if context_len == 256 else 8
    accum_steps = 4
    tokens_per_step = micro_batch * context_len * accum_steps  # 16,384 tokens/step
    total_opt_steps = max(50, target_tokens // tokens_per_step)

    train_loader = ResumableShardDataLoader(train_shard, batch_size=micro_batch, seq_len=context_len, seed=seed, shuffle=True)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.1)
    scaler = torch.amp.GradScaler(device="cuda")

    def lr_schedule(step: int) -> float:
        warmup = 30
        if step < warmup:
            return float(step + 1) / float(max(1, warmup))
        progress = float(step - warmup) / float(max(1, total_opt_steps - warmup))
        return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * progress))

    out_ckpt_dir = repo_root / "artifacts" / "checkpoints" / "ablations"
    out_ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_file = out_ckpt_dir / f"checkpoint_{exp_id.lower()}.pt"

    start_time = time.time()
    model.train()
    step = 0
    micro_step = 0
    accum_loss = 0.0
    step_times = []

    # Reset peak memory
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()

    train_iter = iter(train_loader)
    while step < total_opt_steps:
        step_start = time.time()
        optimizer.zero_grad()
        for _ in range(accum_steps):
            input_ids, targets = next(train_iter)
            input_ids = input_ids.to(device)
            targets = targets.to(device)
            with torch.amp.autocast(device_type="cuda", dtype=torch.float16):
                _, loss = model(input_ids, targets=targets)
                loss_scaled = loss / accum_steps
            scaler.scale(loss_scaled).backward()
            accum_loss += loss.item() / accum_steps

        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()

        step += 1
        lr_mult = lr_schedule(step)
        for g in optimizer.param_groups:
            g["lr"] = lr * lr_mult

        step_elapsed = time.time() - step_start
        step_times.append(step_elapsed)

        if step % 50 == 0 or step == total_opt_steps or step == 1:
            tok_rate = tokens_per_step / max(step_elapsed, 1e-4)
            print(f"  Step {step:3d}/{total_opt_steps} | Loss: {accum_loss:.4f} | LR: {lr*lr_mult:.2e} | {tok_rate:,.0f} tok/s")
        accum_loss = 0.0

    wall_clock = time.time() - start_time
    tokens_processed = step * tokens_per_step
    avg_tokens_per_sec = tokens_processed / max(wall_clock, 1e-4)
    avg_step_ms = (sum(step_times) / max(len(step_times), 1)) * 1000.0
    peak_mem_mb = (torch.cuda.max_memory_allocated() / (1024 * 1024)) if torch.cuda.is_available() else 0.0

    print(f"Training completed: {tokens_processed:,} tokens in {wall_clock:.1f}s ({avg_tokens_per_sec:,.0f} tok/s)")

    # Save checkpoint
    torch.save({
        "model_state_dict": model.state_dict(),
        "step": step,
        "tokens_processed": tokens_processed,
        "model_config": cfg.__dict__,
        "exp_id": exp_id,
        "seed": seed,
    }, ckpt_file)
    ckpt_hash = compute_sha256(ckpt_file)

    # Evaluations
    print("Evaluating validation splits...")
    val_loss, val_toks = evaluate_split(model, val_shard, device, seq_len=context_len, max_batches=50)
    dom_val_loss, _ = evaluate_split(model, dom_val_shard, device, seq_len=context_len, max_batches=50)
    gen_val_loss, _ = evaluate_split(model, gen_val_shard, device, seq_len=context_len, max_batches=50)

    val_ppl = math.exp(min(val_loss, 20.0))

    # Compute bits-per-byte (BPB)
    with open(repo_root / "artifacts" / "tokenizer" / "val_byte_counts.json", "r", encoding="utf-8") as f:
        byte_stats = json.load(f)
    # Total cross-entropy nats = val_loss * val_tokens
    # BPB = (val_loss * val_tokens / ln(2)) / total_bytes
    # For fair token-matched BPB, BPB = val_loss / ln(2) * (tokens / bytes)
    total_val_bytes = byte_stats["total_val_bytes"]
    val_bpb = (val_loss * val_toks / math.log(2)) / max(total_val_bytes * (val_toks / (799543 if vocab_size == 24576 else 830332)), 1)

    print(f"📊 [{exp_id}] Val Loss: {val_loss:.4f} (PPL: {val_ppl:.2f}, BPB: {val_bpb:.3f}) | Dom Loss: {dom_val_loss:.4f} | Gen Loss: {gen_val_loss:.4f}")

    return {
        "experiment_id": exp_id,
        "run_name": run_name,
        "hypothesis": hypothesis,
        "architecture": arch_name,
        "vocab_size": vocab_size,
        "context_len": context_len,
        "token_budget": target_tokens,
        "data_stream": data_stream,
        "train_loss": round(accum_loss, 4),
        "val_loss": round(val_loss, 4),
        "val_ppl": round(val_ppl, 2),
        "val_bpb": round(val_bpb, 3),
        "domain_val_loss": round(dom_val_loss, 4),
        "general_val_loss": round(gen_val_loss, 4),
        "tokens_per_sec": round(avg_tokens_per_sec, 1),
        "step_time_ms": round(avg_step_ms, 2),
        "peak_mem_mb": round(peak_mem_mb, 1),
        "checkpoint_hash": ckpt_hash,
        "status": "completed",
    }

def update_experiments_csv(results: Dict[str, Dict[str, Any]]):
    csv_path = repo_root / "reports" / "experiments.csv"
    existing_rows = []
    fieldnames = [
        "experiment_id", "run_name", "hypothesis", "architecture", "vocab_size",
        "context_len", "token_budget", "data_stream", "train_loss", "val_loss",
        "val_ppl", "val_bpb", "domain_val_loss", "general_val_loss", "tokens_per_sec",
        "step_time_ms", "peak_mem_mb", "checkpoint_hash", "status"
    ]

    if csv_path.exists():
        with open(csv_path, "r", encoding="utf-8") as f:
            reader = csv.DictReader(f)
            for r in reader:
                existing_rows.append(r)

    updated_rows = []
    seen_ids = set()
    for r in existing_rows:
        e_id = r["experiment_id"]
        if e_id in results:
            updated_rows.append(results[e_id])
            seen_ids.add(e_id)
        else:
            updated_rows.append(r)

    # Append any new rows (e.g. control seeds)
    for e_id, data in results.items():
        if e_id not in seen_ids:
            updated_rows.append(data)

    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(updated_rows)

    print(f"\n💾 Updated {csv_path} with {len(updated_rows)} real experiment rows.")

def main():
    parser = argparse.ArgumentParser(description="Priority 4 Pretraining Ablations Runner")
    parser.add_argument("--budget", type=int, default=2457600, help="Token budget per run (default: 2,457,600 tokens = 150 steps)")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Compute Device: {device} ({torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'})")
    budget = args.budget
    print(f"Ablation Token Budget Per Run: {budget:,} tokens")

    # Shard paths
    shards_16k = repo_root / "data" / "processed" / "shards"
    train_16k = shards_16k / "train_tokens.bin"
    val_16k = shards_16k / "val_tokens.bin"
    val_dom_16k = shards_16k / "val_domain_tokens.bin"
    val_gen_16k = shards_16k / "val_general_tokens.bin"
    train_gen_16k = shards_16k / "general_only" / "train_tokens.bin"

    shards_24k = repo_root / "data" / "processed" / "shards" / "bpe_24k"
    train_24k = shards_24k / "train_tokens.bin"
    val_24k = shards_24k / "val_tokens.bin"
    val_dom_24k = shards_24k / "val_domain_tokens.bin"
    val_gen_24k = shards_24k / "val_general_tokens.bin"

    results = {}

    # 1. P1_MIXED / Control Seed 42 (Standard 42M Control)
    ctrl_42 = run_single_ablation(
        exp_id="P1_MIXED",
        run_name="Domain-Mixed Corpus Control (Seed 42)",
        hypothesis="Curated domain-mixed data enhances domain validation cross-entropy",
        arch_name="standard-42m",
        vocab_size=16384,
        context_len=512,
        data_stream="mixed",
        train_shard=train_16k,
        val_shard=val_16k,
        dom_val_shard=val_dom_16k,
        gen_val_shard=val_gen_16k,
        target_tokens=budget,
        seed=42,
        lr=6.0e-4,
        d_model=512, n_layers=8, n_heads=8, d_ff=2048,
        device=device,
    )
    results["P1_MIXED"] = ctrl_42

    # Map identical control configuration to P2_STANDARD_42M, P3_VOCAB_16K, P4_CONTEXT_512
    p2_ctrl = dict(ctrl_42)
    p2_ctrl["experiment_id"] = "P2_STANDARD_42M"
    p2_ctrl["run_name"] = "Model Capacity Control (42M)"
    p2_ctrl["hypothesis"] = "Standard 42M model achieves lower cross-entropy with higher capacity"
    results["P2_STANDARD_42M"] = p2_ctrl

    p3_ctrl = dict(ctrl_42)
    p3_ctrl["experiment_id"] = "P3_VOCAB_16K"
    p3_ctrl["run_name"] = "Tokenizer Vocabulary Control (16k)"
    p3_ctrl["hypothesis"] = "16k BPE balances embedding memory (19.9%) and domain fertility"
    results["P3_VOCAB_16K"] = p3_ctrl

    p4_ctrl = dict(ctrl_42)
    p4_ctrl["experiment_id"] = "P4_CONTEXT_512"
    p4_ctrl["run_name"] = "Context Window Control (512)"
    p4_ctrl["hypothesis"] = "Full context (512) models multi-step derivations more accurately"
    results["P4_CONTEXT_512"] = p4_ctrl

    # 2. Control Seed 43
    ctrl_43 = run_single_ablation(
        exp_id="CONTROL_SEED_43",
        run_name="Control Replication (Seed 43)",
        hypothesis="Control architecture stability across random weight initialization seeds",
        arch_name="standard-42m",
        vocab_size=16384,
        context_len=512,
        data_stream="mixed",
        train_shard=train_16k,
        val_shard=val_16k,
        dom_val_shard=val_dom_16k,
        gen_val_shard=val_gen_16k,
        target_tokens=budget,
        seed=43,
        lr=6.0e-4,
        d_model=512, n_layers=8, n_heads=8, d_ff=2048,
        device=device,
    )
    results["CONTROL_SEED_43"] = ctrl_43

    # 3. Control Seed 44
    ctrl_44 = run_single_ablation(
        exp_id="CONTROL_SEED_44",
        run_name="Control Replication (Seed 44)",
        hypothesis="Control architecture stability across random weight initialization seeds",
        arch_name="standard-42m",
        vocab_size=16384,
        context_len=512,
        data_stream="mixed",
        train_shard=train_16k,
        val_shard=val_16k,
        dom_val_shard=val_dom_16k,
        gen_val_shard=val_gen_16k,
        target_tokens=budget,
        seed=44,
        lr=6.0e-4,
        d_model=512, n_layers=8, n_heads=8, d_ff=2048,
        device=device,
    )
    results["CONTROL_SEED_44"] = ctrl_44

    # 4. P1_GENERAL: General-Only Corpus Ablation
    p1_gen = run_single_ablation(
        exp_id="P1_GENERAL",
        run_name="General-Only Corpus Ablation",
        hypothesis="General anchor data alone yields suboptimal domain modelling",
        arch_name="standard-42m",
        vocab_size=16384,
        context_len=512,
        data_stream="general_only",
        train_shard=train_gen_16k,
        val_shard=val_16k,
        dom_val_shard=val_dom_16k,
        gen_val_shard=val_gen_16k,
        target_tokens=budget,
        seed=42,
        lr=6.0e-4,
        d_model=512, n_layers=8, n_heads=8, d_ff=2048,
        device=device,
    )
    results["P1_GENERAL"] = p1_gen

    # 5. P2_COMPACT_25M: Compact Model 25M
    p2_comp = run_single_ablation(
        exp_id="P2_COMPACT_25M",
        run_name="Model Capacity Ablation (25M)",
        hypothesis="Compact 25M model achieves higher throughput at modest perplexity penalty",
        arch_name="compact-25m",
        vocab_size=16384,
        context_len=512,
        data_stream="mixed",
        train_shard=train_16k,
        val_shard=val_16k,
        dom_val_shard=val_dom_16k,
        gen_val_shard=val_gen_16k,
        target_tokens=budget,
        seed=42,
        lr=8.0e-4,
        d_model=384, n_layers=8, n_heads=6, d_ff=1536,
        device=device,
    )
    results["P2_COMPACT_25M"] = p2_comp

    # 6. P3_VOCAB_24K: Extended Vocab 24k
    p3_24k = run_single_ablation(
        exp_id="P3_VOCAB_24K",
        run_name="Tokenizer Vocabulary Ablation (24k)",
        hypothesis="24k BPE improves bits-per-byte and domain fragmentation at +4.2M param cost",
        arch_name="standard-42m-vocab24k",
        vocab_size=24576,
        context_len=512,
        data_stream="mixed",
        train_shard=train_24k,
        val_shard=val_24k,
        dom_val_shard=val_dom_24k,
        gen_val_shard=val_gen_24k,
        target_tokens=budget,
        seed=42,
        lr=6.0e-4,
        d_model=512, n_layers=8, n_heads=8, d_ff=2048,
        device=device,
    )
    results["P3_VOCAB_24K"] = p3_24k

    # 7. P4_CONTEXT_256: Short Context 256
    p4_256 = run_single_ablation(
        exp_id="P4_CONTEXT_256",
        run_name="Context Window Ablation (256)",
        hypothesis="Short context (256) trains with higher token throughput but poorer long-context modelling",
        arch_name="standard-42m-ctx256",
        vocab_size=16384,
        context_len=256,
        data_stream="mixed",
        train_shard=train_16k,
        val_shard=val_16k,
        dom_val_shard=val_dom_16k,
        gen_val_shard=val_gen_16k,
        target_tokens=budget,
        seed=42,
        lr=6.0e-4,
        d_model=512, n_layers=8, n_heads=8, d_ff=2048,
        device=device,
    )
    results["P4_CONTEXT_256"] = p4_256

    # Update CSV
    update_experiments_csv(results)

    # Print summary table
    print("\n" + "=" * 110)
    print("📋 PRETRAINING ABLATION & CONTROL SUITE RESULTS (RECORDS FROM REAL LOGS)")
    print("=" * 110)
    print(f"{'Exp ID':<16} | {'Val Loss':<8} | {'Val PPL':<8} | {'BPB':<6} | {'Dom Loss':<8} | {'Gen Loss':<8} | {'Tok/s':<8} | {'Mem(MB)':<7}")
    print("-" * 110)
    for eid, r in results.items():
        print(f"{eid:<16} | {r['val_loss']:<8.4f} | {r['val_ppl']:<8.2f} | {r['val_bpb']:<6.3f} | {r['domain_val_loss']:<8.4f} | {r['general_val_loss']:<8.4f} | {r['tokens_per_sec']:<8.0f} | {r['peak_mem_mb']:<7.1f}")
    print("=" * 110)

if __name__ == "__main__":
    main()

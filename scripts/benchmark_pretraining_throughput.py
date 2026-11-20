"""Benchmark real training throughput and VRAM on NVIDIA RTX 3050 Laptop GPU."""

import sys
import time
from pathlib import Path
import torch

repo_root = Path(__file__).resolve().parent.parent
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))

from src.model.transformer import DecoderOnlyTransformer, ModelConfig
from src.training.trainer import configure_adamw_optimizer

def benchmark_throughput(batch_size: int = 8, seq_len: int = 512, num_steps: int = 50, warmup_steps: int = 10):
    print("=" * 70)
    print(f"⚡ RUNNING PRETRAINING THROUGHPUT BENCHMARK (Batch={batch_size}, Seq={seq_len})")
    print("=" * 70)
    
    assert torch.cuda.is_available(), "CUDA device required for benchmark"
    device = torch.device("cuda")
    gpu_name = torch.cuda.get_device_name(0)
    total_vram_mb = torch.cuda.get_device_properties(0).total_memory / (1024 * 1024)
    print(f"Device: {gpu_name} (Total VRAM: {total_vram_mb:.1f} MB)")

    # Model Config (41.95M standard student model)
    model_cfg = ModelConfig(
        vocab_size=16384,
        max_seq_len=seq_len,
        d_model=512,
        n_layers=8,
        n_heads=8,
        d_ff=2048,
        dropout=0.1,
        positional_encoding="rope",
        activation="swiglu",
        norm_type="rmsnorm",
        tie_embeddings=True,
        attn_mode="fused",
        seed=42,
    )
    model = DecoderOnlyTransformer(model_cfg).to(device)
    param_count = sum(p.numel() for p in model.parameters())
    print(f"Model: {model_cfg.vocab_size} vocab, {model_cfg.n_layers}L, {model_cfg.d_model}D, {param_count:,} parameters")

    optimizer = configure_adamw_optimizer(model, lr=6.0e-4, weight_decay=0.1)
    scaler = torch.amp.GradScaler(device="cuda")

    # Generate synthetic batch
    tokens_per_step = batch_size * seq_len
    x = torch.randint(0, model_cfg.vocab_size, (batch_size, seq_len), device=device)
    y = x.clone()

    torch.cuda.reset_peak_memory_stats(device)
    torch.cuda.synchronize()

    # Warmup
    print(f"Running {warmup_steps} warmup steps...")
    for _ in range(warmup_steps):
        optimizer.zero_grad()
        with torch.amp.autocast(device_type="cuda", dtype=torch.float16):
            _, loss = model(x, targets=y)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()
    torch.cuda.synchronize()

    # Benchmark timed loop
    print(f"Benchmarking {num_steps} steps...")
    t0 = time.time()
    for _ in range(num_steps):
        optimizer.zero_grad()
        with torch.amp.autocast(device_type="cuda", dtype=torch.float16):
            _, loss = model(x, targets=y)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()
    torch.cuda.synchronize()
    t1 = time.time()

    elapsed = t1 - t0
    total_tokens = tokens_per_step * num_steps
    tokens_per_sec = total_tokens / elapsed
    ms_per_step = (elapsed / num_steps) * 1000

    peak_alloc_mb = torch.cuda.max_memory_allocated(device) / (1024 * 1024)
    peak_res_mb = torch.cuda.max_memory_reserved(device) / (1024 * 1024)

    print("\n" + "=" * 70)
    print("📊 BENCHMARK RESULTS")
    print("=" * 70)
    print(f"  • Tokens per Step:       {tokens_per_step:,}")
    print(f"  • Elapsed Time:          {elapsed:.2f} s ({num_steps} steps)")
    print(f"  • Milliseconds per Step: {ms_per_step:.2f} ms")
    print(f"  • Real Throughput:       {tokens_per_sec:,.1f} tokens/second")
    print(f"  • Peak Allocated VRAM:   {peak_alloc_mb:.1f} MB ({(peak_alloc_mb/total_vram_mb)*100:.1f}% of total)")
    print(f"  • Peak Reserved VRAM:    {peak_res_mb:.1f} MB ({(peak_res_mb/total_vram_mb)*100:.1f}% of total)")
    print("-" * 70)

    # Calculate real-time projections
    corpus_tokens = 8401848
    steps_1_epoch = corpus_tokens / tokens_per_step
    time_1_epoch_sec = steps_1_epoch * (ms_per_step / 1000)
    time_500_steps_sec = 500 * (ms_per_step / 1000)
    time_1000_steps_sec = 1000 * (ms_per_step / 1000)

    print(f"  • 500 Steps Duration:    {time_500_steps_sec:.1f} s ({time_500_steps_sec/60:.2f} min) -> {500*tokens_per_step:,} tokens")
    print(f"  • 1,000 Steps Duration:  {time_1000_steps_sec:.1f} s ({time_1000_steps_sec/60:.2f} min) -> {1000*tokens_per_step:,} tokens")
    print(f"  • 1 Full Epoch (8.4M):   {time_1_epoch_sec:.1f} s ({time_1_epoch_sec/60:.2f} min) -> {steps_1_epoch:.0f} steps")
    print("=" * 70)

    return {
        "batch_size": batch_size,
        "seq_len": seq_len,
        "tokens_per_sec": tokens_per_sec,
        "ms_per_step": ms_per_step,
        "peak_alloc_mb": peak_alloc_mb,
        "peak_res_mb": peak_res_mb,
    }

if __name__ == "__main__":
    benchmark_throughput(batch_size=8, seq_len=512, num_steps=50)
    benchmark_throughput(batch_size=16, seq_len=512, num_steps=50)

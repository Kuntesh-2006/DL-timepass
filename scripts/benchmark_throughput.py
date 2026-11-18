"""Empirical throughput, latency, and memory benchmark script for real 42M student model.

Strict Rule 5 Compliance: Measures actual execution performance without extrapolation.
"""

import csv
from pathlib import Path
import sys
import time
import torch
import torch.nn as nn
import yaml

# Ensure project root is on sys.path
repo_root = Path(__file__).resolve().parent.parent
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))

from src.model.transformer import DecoderOnlyTransformer, ModelConfig
from src.training.trainer import configure_adamw_optimizer


def get_memory_mb(device: torch.device) -> float:
    """Retrieve peak memory in megabytes for device."""
    if device.type == "cuda":
        return torch.cuda.max_memory_allocated(device) / (1024 * 1024)
    try:
        import psutil
        process = psutil.Process()
        return process.memory_info().rss / (1024 * 1024)
    except Exception:
        return 0.0


def benchmark_configuration(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    precision: str,
    batch_size: int = 8,
    seq_len: int = 512,
    num_steps: int = 30,
    warmup_steps: int = 5,
) -> dict:
    """Measure empirical step times, throughput (tokens/sec), and peak memory for 30 steps."""
    model.train()
    tokens_per_step = batch_size * seq_len

    amp_enabled = precision in ("fp16", "bf16") and device.type == "cuda"
    amp_dtype = torch.float16 if precision == "fp16" else torch.bfloat16
    scaler = torch.amp.GradScaler(device="cuda") if amp_enabled and precision == "fp16" else None

    # Synthetic batch of shape (batch_size, seq_len)
    inputs = torch.randint(0, model.config.vocab_size, (batch_size, seq_len), device=device)
    targets = inputs.clone()

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize(device)

    step_times = []

    print(f"\nRunning benchmark: device={device.type}, precision={precision}, batch_size={batch_size}, seq_len={seq_len}...")

    for step in range(num_steps):
        t0 = time.perf_counter()

        optimizer.zero_grad()
        with torch.amp.autocast(device_type=device.type, dtype=amp_dtype, enabled=amp_enabled):
            _, loss = model(inputs, targets=targets)

        if scaler is not None:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

        if device.type == "cuda":
            torch.cuda.synchronize(device)

        t1 = time.perf_counter()
        dt = t1 - t0

        if step >= warmup_steps:
            step_times.append(dt)

    measured_steps = len(step_times)
    mean_step_sec = sum(step_times) / measured_steps
    mean_step_ms = mean_step_sec * 1000.0
    tokens_per_sec = tokens_per_step / mean_step_sec
    peak_mem_mb = get_memory_mb(device)

    return {
        "device": device.type if device.type == "cpu" else f"{device.type}_{torch.cuda.get_device_name(0).replace(' ', '_')}",
        "precision": precision,
        "parameters": model.count_parameters()["total_parameters"],
        "batch_size": batch_size,
        "seq_len": seq_len,
        "tokens_per_step": tokens_per_step,
        "measured_steps": measured_steps,
        "mean_step_time_ms": round(mean_step_ms, 2),
        "tokens_per_sec": round(tokens_per_sec, 2),
        "peak_memory_mb": round(peak_mem_mb, 2),
        "measurement_status": "MEASURED_EMPIRICAL",
    }


def main():
    print("=" * 75)
    print("🔬 EMPIRICAL HARDWARE THROUGHPUT BENCHMARK (REAL 42M MODEL)")
    print("   [STRICT RULE 5: REAL MEASURED NUMBERS ONLY - NO EXTRAPOLATION]")
    print("=" * 75)

    # 1. Load real model config
    model_yaml_path = repo_root / "configs" / "model.yaml"
    model = DecoderOnlyTransformer.from_yaml(model_yaml_path)
    print(f"Loaded architecture: {model.config.name} ({model.count_parameters()['total_parameters']:,} parameters)")

    cuda_avail = torch.cuda.is_available()
    device = torch.device("cuda:0" if cuda_avail else "cpu")
    device_name = "cuda" if cuda_avail else "cpu"
    print(f"Target execution device: {device} ({'GPU: ' + torch.cuda.get_device_name(0) if cuda_avail else 'Host CPU'})")

    precisions = ["fp32"]
    if cuda_avail:
        precisions.extend(["fp16", "bf16"])

    # Batch size: on CPU use batch size 4 or 8 to complete in bounded test time; on GPU use 16 or 32
    batch_size = 4 if not cuda_avail else 16
    seq_len = 512

    results = []
    optimizer = configure_adamw_optimizer(model, lr=6.0e-4, weight_decay=0.1)

    for prec in precisions:
        res = benchmark_configuration(
            model=model,
            optimizer=optimizer,
            device=device,
            precision=prec,
            batch_size=batch_size,
            seq_len=seq_len,
            num_steps=30,
            warmup_steps=5,
        )
        results.append(res)
        print(f"  • Precision:         {prec}")
        print(f"  • Mean Step Latency: {res['mean_step_time_ms']:.2f} ms")
        print(f"  • Real Throughput:   {res['tokens_per_sec']:.2f} tokens/sec")
        print(f"  • Peak Memory:       {res['peak_memory_mb']:.2f} MB")

    # Output CSV table
    device_slug = "cpu" if not cuda_avail else f"cuda_{torch.cuda.get_device_name(0).lower().replace(' ', '_').replace('-', '_')}"
    out_dir = repo_root / "reports" / "tables"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_csv = out_dir / f"benchmark_{device_slug}.csv"

    fieldnames = [
        "device",
        "precision",
        "parameters",
        "batch_size",
        "seq_len",
        "tokens_per_step",
        "measured_steps",
        "mean_step_time_ms",
        "tokens_per_sec",
        "peak_memory_mb",
        "measurement_status",
    ]

    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(results)

    print("\n" + "=" * 75)
    print(f"✅ Saved empirical benchmark table to: {out_csv}")
    print("=" * 75)


if __name__ == "__main__":
    main()

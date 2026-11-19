"""Google Colab & Kaggle GPU Hardware Benchmark and Pretraining Runner.

Usage in Colab / Kaggle cell:
  !python scripts/colab_runner.py
"""

import os
from pathlib import Path
import subprocess
import sys
import torch

repo_root = Path(__file__).resolve().parent.parent


def check_gpu_environment():
    print("=" * 75)
    print("🚀 COLAB / KAGGLE GPU ENVIRONMENT VERIFICATION")
    print("=" * 75)

    if not torch.cuda.is_available():
        print("  ❌ CUDA is NOT available! Please switch your Colab/Kaggle runtime to GPU (e.g. T4 or A100).")
        sys.exit(1)

    device_name = torch.cuda.get_device_name(0)
    device_props = torch.cuda.get_device_properties(0)
    vram_gb = device_props.total_memory / (1024 ** 3)
    compute_cap = f"{device_props.major}.{device_props.minor}"

    print(f"  • GPU Model:         {device_name}")
    print(f"  • Total VRAM:        {vram_gb:.2f} GB")
    print(f"  • Compute Capability: {compute_cap}")
    print(f"  • PyTorch Version:   {torch.__version__}")
    print(f"  • BF16 Supported:    {torch.cuda.is_bf16_supported()}")
    return device_name, vram_gb


def run_gpu_benchmark():
    print("\n" + "=" * 75)
    print("🔬 EXECUTING EMPIRICAL GPU THROUGHPUT BENCHMARK (REAL 42M MODEL)")
    print("=" * 75)

    benchmark_script = repo_root / "scripts" / "benchmark_throughput.py"
    subprocess.check_call([sys.executable, str(benchmark_script)])

    # Locate generated benchmark csv
    csv_dir = repo_root / "reports" / "tables"
    cuda_csvs = list(csv_dir.glob("benchmark_cuda_*.csv"))
    if cuda_csvs:
        latest_csv = sorted(cuda_csvs, key=lambda p: p.stat().st_mtime)[-1]
        print(f"\n✅ Benchmark completed successfully! Result file: {latest_csv.name}")
        print("-" * 75)
        with open(latest_csv, "r", encoding="utf-8") as f:
            print(f.read())
    else:
        print("⚠️ Warning: Could not locate benchmark_cuda_*.csv output.")


def print_training_instructions():
    print("=" * 75)
    print("📋 PRETRAINING LAUNCH INSTRUCTIONS (AUTO-RESUMING)")
    print("=" * 75)
    print("To launch training with automatic session resumption (safe against Colab/Kaggle disconnections):")
    print("  python -m src.training.pretrain --config configs/train.yaml")
    print("\nIf disconnected, simply re-run the same command in a new session; it will resume from checkpoint_last.pt seamlessly.")
    print("=" * 75)


def main():
    check_gpu_environment()
    run_gpu_benchmark()
    print_training_instructions()


if __name__ == "__main__":
    main()

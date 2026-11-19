"""Plotting script for pretraining curves and compulsory ablations (P1-P4).

Generates publication-quality figures:
- reports/figures/training_loss_curves.png (Loss & Perplexity over steps)
- reports/figures/training_dynamics.png (Learning rate schedule & gradient norm)
- reports/figures/ablation_comparison.png (Throughput, bits-per-byte, domain vs general loss)
"""

from pathlib import Path
import json
import csv
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent
FIG_DIR = REPO_ROOT / "reports" / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)


def load_train_logs(log_path: Path):
    steps = []
    train_loss = []
    val_loss = []
    val_ppl = []
    lrs = []
    grad_norms = []
    tok_per_sec = []

    if not log_path.exists():
        return None

    with open(log_path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            entry = json.loads(line)
            step = entry.get("step")
            if step is not None:
                steps.append(step)
                if "train_loss" in entry: train_loss.append(entry["train_loss"])
                if "val_loss" in entry: val_loss.append(entry["val_loss"])
                if "val_perplexity" in entry: val_ppl.append(entry["val_perplexity"])
                if "lr" in entry: lrs.append(entry["lr"])
                if "grad_norm" in entry: grad_norms.append(entry["grad_norm"])
                if "tokens_per_sec" in entry: tok_per_sec.append(entry["tokens_per_sec"])

    return {
        "steps": steps,
        "train_loss": train_loss,
        "val_loss": val_loss,
        "val_ppl": val_ppl,
        "lr": lrs,
        "grad_norm": grad_norms,
        "tok_per_sec": tok_per_sec,
    }


def plot_training_curves(log_data, out_path: Path):
    if not log_data or not log_data["train_loss"]:
        print("No training log data available to plot.")
        return

    fig, axes = plt.subplots(2, 2, figsize=(14, 10))

    # 1. Training & Validation Loss
    ax1 = axes[0, 0]
    ax1.plot(log_data["train_loss"], label="Train Loss", color="#1f77b4", alpha=0.8)
    if log_data["val_loss"]:
        val_x = np.linspace(0, len(log_data["train_loss"]), len(log_data["val_loss"]))
        ax1.plot(val_x, log_data["val_loss"], label="Validation Loss", color="#ff7f0e", marker="o")
    ax1.set_title("Cross-Entropy Loss Progression", fontsize=12, fontweight="bold")
    ax1.set_xlabel("Logged Step")
    ax1.set_ylabel("Cross-Entropy Loss")
    ax1.grid(True, linestyle="--", alpha=0.5)
    ax1.legend()

    # 2. Perplexity
    ax2 = axes[0, 1]
    if log_data["val_ppl"]:
        val_x = np.linspace(0, len(log_data["train_loss"]), len(log_data["val_ppl"]))
        ax2.plot(val_x, log_data["val_ppl"], label="Validation Perplexity", color="#2ca02c", marker="s")
        ax2.set_title("Validation Perplexity", fontsize=12, fontweight="bold")
        ax2.set_xlabel("Logged Step")
        ax2.set_ylabel("Perplexity")
        ax2.grid(True, linestyle="--", alpha=0.5)
        ax2.legend()

    # 3. Learning Rate Schedule
    ax3 = axes[1, 0]
    if log_data["lr"]:
        ax3.plot(log_data["lr"], label="Learning Rate", color="#9467bd")
        ax3.set_title("Cosine Annealing Schedule with Warmup", fontsize=12, fontweight="bold")
        ax3.set_xlabel("Logged Step")
        ax3.set_ylabel("Learning Rate")
        ax3.grid(True, linestyle="--", alpha=0.5)
        ax3.legend()

    # 4. Gradient Norm Stability
    ax4 = axes[1, 1]
    if log_data["grad_norm"]:
        ax4.plot(log_data["grad_norm"], label="Gradient Norm ||g||", color="#d62728", alpha=0.7)
        ax4.axhline(1.0, color="black", linestyle=":", label="Clip Threshold (1.0)")
        ax4.set_title("Gradient Norm Stability", fontsize=12, fontweight="bold")
        ax4.set_xlabel("Logged Step")
        ax4.set_ylabel("L2 Norm")
        ax4.grid(True, linestyle="--", alpha=0.5)
        ax4.legend()

    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()
    print(f"✅ Training curves saved to: {out_path}")


def plot_ablation_summary(registry_csv: Path, out_path: Path):
    if not registry_csv.exists():
        return

    runs = []
    with open(registry_csv, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for r in reader:
            if r.get("status") == "completed" and r.get("val_loss"):
                runs.append(r)

    if not runs:
        print("No completed experiment runs registered yet for ablation summary figure.")
        return

    names = [r["experiment_id"] for r in runs]
    val_losses = [float(r["val_loss"]) for r in runs]
    throughputs = [float(r["tokens_per_sec"]) if r.get("tokens_per_sec") else 0.0 for r in runs]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    ax1.bar(names, val_losses, color="#1f77b4", alpha=0.85)
    ax1.set_title("Validation Loss Comparison (Ablations P1-P4)", fontsize=12, fontweight="bold")
    ax1.set_ylabel("Validation Loss")
    ax1.tick_params(axis="x", rotation=30)
    ax1.grid(True, linestyle="--", alpha=0.5)

    ax2.bar(names, throughputs, color="#2ca02c", alpha=0.85)
    ax2.set_title("Training Throughput Comparison", fontsize=12, fontweight="bold")
    ax2.set_ylabel("Tokens / Second")
    ax2.tick_params(axis="x", rotation=30)
    ax2.grid(True, linestyle="--", alpha=0.5)

    plt.tight_layout()
    plt.savefig(out_path, dpi=300)
    plt.close()
    print(f"✅ Ablation summary saved to: {out_path}")


def main():
    log_data = load_train_logs(REPO_ROOT / "artifacts" / "train_logs.jsonl")
    if log_data:
        plot_training_curves(log_data, FIG_DIR / "training_curves.png")
    plot_ablation_summary(REPO_ROOT / "reports" / "experiments.csv", FIG_DIR / "ablation_comparison.png")


if __name__ == "__main__":
    main()

"""Cross-platform launcher for Phase 6 Pretraining and Compulsory Experiments (P1-P4).

Follows AGENTS.md:
- MAIN RUN: Standard 42M config on mixed corpus (30M tokens).
- P1: General-only vs Mixed corpus (10M tokens each). Reports domain vs general val loss.
- P2: Model capacity scaling (25M vs 42M, 10M tokens each). Reports capability & cost.
- P3: Tokenizer vocabularies (16k vs 24k, 10M tokens each). Reports loss/char, BPB, speed.
- P4: Context window (256 vs 512, 10M tokens each). Reports long-context loss & cost.
"""

import argparse
import csv
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import subprocess
import sys
import time
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

CONFIGS_DIR = REPO_ROOT / "configs" / "experiments"
REGISTRY_CSV = REPO_ROOT / "reports" / "experiments.csv"


EXPERIMENT_ORDER = [
    ("MAIN_RUN", "main_run.yaml", "Main Pretraining Run (Standard-42M, 30M tokens)"),
    ("P1_GENERAL", "p1_general_only.yaml", "P1 General-Only Ablation (10M tokens)"),
    ("P1_MIXED", "p1_mixed.yaml", "P1 Mixed Corpus Control (10M tokens)"),
    ("P2_COMPACT_25M", "p2_compact_25m.yaml", "P2 Compact Model 25M Ablation (10M tokens)"),
    ("P3_VOCAB_24K", "p3_vocab_24k.yaml", "P3 Extended Vocab 24k Ablation (10M tokens)"),
    ("P4_CONTEXT_256", "p4_context_256.yaml", "P4 Short Context 256 Ablation (10M tokens)"),
]


def update_registry_entry(exp_id: str, updates: dict):
    if not REGISTRY_CSV.exists():
        return

    rows = []
    with open(REGISTRY_CSV, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        fieldnames = reader.fieldnames
        for r in reader:
            if r.get("experiment_id") == exp_id:
                r.update(updates)
            rows.append(r)

    with open(REGISTRY_CSV, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def run_experiment(exp_id: str, cfg_filename: str, desc: str, device: str = "cuda", dry_run: bool = False):
    cfg_path = CONFIGS_DIR / cfg_filename
    if not cfg_path.exists():
        print(f"❌ Missing config file: {cfg_path}")
        return False

    print("\n" + "=" * 75)
    print(f"🚀 LAUNCHING EXPERIMENT [{exp_id}]: {desc}")
    print(f"   Config: {cfg_path.relative_to(REPO_ROOT)}")
    print(f"   Target Device: {device.upper()}")
    print("=" * 75)

    if dry_run:
        print(f"[DRY RUN] Would execute: python -m src.training.pretrain --config {cfg_path} --device {device}")
        return True

    cmd = [
        sys.executable, "-m", "src.training.pretrain",
        "--config", str(cfg_path),
    ]

    start_time = time.time()
    try:
        proc = subprocess.run(cmd, cwd=str(REPO_ROOT), check=True)
        elapsed = time.time() - start_time
        print(f"✅ Experiment [{exp_id}] completed successfully in {elapsed:.1f}s.")
        update_registry_entry(exp_id, {"status": "completed"})
        return True
    except subprocess.CalledProcessError as e:
        print(f"❌ Experiment [{exp_id}] failed with exit code {e.returncode}.")
        update_registry_entry(exp_id, {"status": "failed"})
        return False


def main():
    parser = argparse.ArgumentParser(description="Phase 6 Pretraining & Ablation Suite Launcher")
    parser.add_argument("--run", type=str, default="all", choices=["all", "main", "p1", "p2", "p3", "p4", "dry-run"], help="Experiment suite to run")
    parser.add_argument("--device", type=str, default="cuda", choices=["cuda", "cpu"], help="Compute device")
    parser.add_argument("--dry-run", action="store_true", help="Print experiment plan and verify configs without execution")
    args = parser.parse_args()

    print(f"Phase 6 Pretraining Suite: Selection='{args.run}', Device='{args.device}', DryRun={args.dry_run}")

    if args.dry_run or args.run == "dry-run":
        print("\n--- EXPERIMENT SUITE DRY RUN PLAN ---")
        for exp_id, cfg_file, desc in EXPERIMENT_ORDER:
            cfg = yaml.safe_load((CONFIGS_DIR / cfg_file).read_text(encoding="utf-8"))
            tok_budget = cfg.get("training", {}).get("target_tokens", 0)
            seq_len = cfg.get("training", {}).get("seq_len", 512)
            vocab = cfg.get("model", {}).get("vocab_size", 16384)
            print(f"  • {exp_id:16s} | Vocab={vocab:5d} | Ctx={seq_len:3d} | Tokens={tok_budget:10,d} | {desc}")
        return

    # Filter target experiments
    targets = []
    if args.run == "all":
        targets = EXPERIMENT_ORDER
    elif args.run == "main":
        targets = [EXPERIMENT_ORDER[0]]
    elif args.run == "p1":
        targets = [EXPERIMENT_ORDER[1], EXPERIMENT_ORDER[2]]
    elif args.run == "p2":
        targets = [EXPERIMENT_ORDER[3]]
    elif args.run == "p3":
        targets = [EXPERIMENT_ORDER[4]]
    elif args.run == "p4":
        targets = [EXPERIMENT_ORDER[5]]

    successes = 0
    for exp_id, cfg_file, desc in targets:
        ok = run_experiment(exp_id, cfg_file, desc, device=args.device, dry_run=args.dry_run)
        if ok:
            successes += 1
        else:
            print(f"⚠️ Halting sequence due to failure in {exp_id}.")
            break

    print(f"\nCompleted {successes}/{len(targets)} experiment runs.")

    # Generate curves and summary plots if any runs completed
    plot_script = REPO_ROOT / "scripts" / "plot_training_curves.py"
    if plot_script.exists():
        subprocess.run([sys.executable, str(plot_script)], cwd=str(REPO_ROOT))


if __name__ == "__main__":
    main()

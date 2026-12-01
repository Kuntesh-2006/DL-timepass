"""CLI Runner for Phase 7A: M3 Conversational SFT.

Usage:
  Evaluate untouched M3 baseline on validation token shard only:
    python scripts/run_m3_sft.py --config configs/experiments/m3_sft.yaml --eval-baseline-only

  Run Stage 7A Conversational SFT:
    python scripts/run_m3_sft.py --config configs/experiments/m3_sft.yaml
"""

import argparse
import json
import sys
from pathlib import Path

import torch
import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.training.dataset import ResumableShardDataLoader
from src.training.m3_sft import (
    build_model_from_config,
    compute_sha256,
    evaluate_forgetting_shard,
    load_m3_base_checkpoint,
    run_m3_sft,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Phase 7A M3 Conversational SFT Runner")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/experiments/m3_sft.yaml",
        help="Path to Stage 7A experiment YAML config",
    )
    parser.add_argument(
        "--resume",
        type=str,
        default=None,
        help="Optional path to checkpoint_last.pt to resume from",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Override device ('cuda' or 'cpu')",
    )
    parser.add_argument(
        "--eval-baseline-only",
        action="store_true",
        help="Only evaluate the untouched M3 base checkpoint on the validation token shard",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg_path = REPO_ROOT / args.config
    with open(cfg_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    if args.eval_baseline_only:
        device_str = args.device or cfg.get("device") or ("cuda" if torch.cuda.is_available() else "cpu")
        device = torch.device(device_str)
        amp_enabled = (device.type == "cuda") and (cfg["training"].get("mixed_precision", "fp16") == "fp16")

        tok_sha = compute_sha256(REPO_ROOT / cfg["data"]["tokenizer_path"])
        model = build_model_from_config(REPO_ROOT / cfg["model"]["config_path"])
        base_info = load_m3_base_checkpoint(
            REPO_ROOT / cfg["checkpoints"]["base_checkpoint"],
            model,
            expected_tokenizer_sha256=tok_sha,
        )
        model.to(device)

        shard_loader = ResumableShardDataLoader(
            REPO_ROOT / cfg["data"]["forgetting_val_shard"],
            batch_size=int(cfg["training"]["micro_batch_size"]),
            seq_len=int(cfg["training"]["max_seq_len"]),
            seed=int(cfg.get("seed", 42)),
            shuffle=False,
        )
        baseline = evaluate_forgetting_shard(
            model,
            shard_loader,
            device,
            amp_enabled=amp_enabled,
            threshold=float(cfg["data"].get("forgetting_loss_increase_threshold", 0.30)),
        )
        print(json.dumps({"base_info": base_info, "baseline_forgetting_eval": baseline}, indent=2))
        return

    resume_path = Path(args.resume) if args.resume else None
    result = run_m3_sft(cfg, repo_root=REPO_ROOT, resume_from=resume_path, device_override=args.device)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

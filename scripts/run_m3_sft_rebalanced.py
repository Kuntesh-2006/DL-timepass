"""CLI Runner for Phase 7A-R: M3 Rebalanced SFT + Controlled Pretraining Replay."""

import argparse
import json
import sys
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.training.m3_sft_rebalanced import run_m3_sft_rebalanced


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 7A-R M3 Rebalanced SFT Runner")
    parser.add_argument("--config", type=str, default="configs/experiments/m3_sft_rebalanced.yaml")
    parser.add_argument("--device", type=str, default=None)
    args = parser.parse_args()

    with open(REPO_ROOT / args.config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    result = run_m3_sft_rebalanced(cfg, repo_root=REPO_ROOT, device_override=args.device)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()

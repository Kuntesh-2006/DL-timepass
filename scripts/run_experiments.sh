#!/usr/bin/env bash
# ==============================================================================
# Phase 6: Pretraining and Compulsory Experiments (P1-P4) Launcher
# Follows AGENTS.md:
# Standard Band (25-50M), PyTorch from scratch, deterministic logging.
# ==============================================================================

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "${REPO_ROOT}"

DEVICE="${1:-cuda}"
SUITE="${2:-all}"

echo "======================================================================"
echo "🚀 PHASE 6 PRETRAINING & ABLATION EXPERIMENTS"
echo "   Target Device: ${DEVICE}"
echo "   Suite:         ${SUITE}"
echo "======================================================================"

python scripts/run_experiments.py --run "${SUITE}" --device "${DEVICE}"

echo "======================================================================"
echo "✅ Experiments suite execution finished."
echo "======================================================================"

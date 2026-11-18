#!/usr/bin/env bash
# Phase 5 Smoke Test & Checkpoint Resumption Verification Script
# Strict Rule 5 Compliance: Every reported metric is SMOKE / PILOT only.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"

echo "======================================================================="
echo "🚀 EXECUTING PHASE 5 SMOKE TEST & CHECKPOINT RESUMPTION SUITE"
echo "======================================================================="

cd "${REPO_ROOT}"

# Run the 200-step uninterrupted vs resumed verification test
python scripts/run_training_resume_test.py

echo "======================================================================="
echo "🎉 ALL PHASE 5 SMOKE & RESUME CHECKS PASSED (Exit Code 0)"
echo "======================================================================="

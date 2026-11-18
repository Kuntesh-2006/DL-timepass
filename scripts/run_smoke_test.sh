#!/usr/bin/env bash
set -euo pipefail

echo "=============================================="
echo "Running Domain-LLM-Agent Smoke Test Script"
echo "=============================================="

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(dirname "$SCRIPT_DIR")"

cd "$REPO_ROOT"
python scripts/run_smoke_test.py

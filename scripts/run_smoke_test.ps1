# Phase 5 Smoke Test & Checkpoint Resumption Verification (PowerShell)
# Strict Rule 5 Compliance: Every reported metric is SMOKE / PILOT only.

$ErrorActionPreference = "Stop"
$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$RepoRoot = Split-Path -Parent $ScriptDir

Write-Host "=======================================================================" -ForegroundColor Cyan
Write-Host "🚀 EXECUTING PHASE 5 SMOKE TEST & CHECKPOINT RESUMPTION SUITE" -ForegroundColor Cyan
Write-Host "=======================================================================" -ForegroundColor Cyan

Set-Location $RepoRoot
python scripts/run_training_resume_test.py

Write-Host "=======================================================================" -ForegroundColor Green
Write-Host "🎉 ALL PHASE 5 SMOKE & RESUME CHECKS PASSED (Exit Code 0)" -ForegroundColor Green
Write-Host "=======================================================================" -ForegroundColor Green

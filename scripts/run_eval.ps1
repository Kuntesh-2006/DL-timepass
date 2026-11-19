$ErrorActionPreference = "Stop"

Write-Host "=============================================="
Write-Host "Running Domain-LLM-Agent Deterministic Evaluation"
Write-Host "=============================================="

$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$RepoRoot = Split-Path -Parent $ScriptDir

Set-Location $RepoRoot
python scripts/run_eval.py @args

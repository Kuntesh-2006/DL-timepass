#!/usr/bin/env python3
"""Script to audit and report exact parameter counts and per-module breakdown (Rule 3)."""

import csv
import json
from pathlib import Path
import sys

# Ensure repository root is on sys.path
REPO_ROOT = Path(__file__).parent.parent.resolve()
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.model.transformer import DecoderOnlyTransformer


def main():
    config_path = REPO_ROOT / "configs" / "model.yaml"
    model = DecoderOnlyTransformer.from_yaml(config_path)
    counts = model.count_parameters()

    total_m = counts["total_parameters"] / 1e6
    unique_m = counts["unique_parameters"] / 1e6
    trainable_m = counts["trainable_parameters"] / 1e6
    non_embed_m = counts["non_embedding_parameters"] / 1e6

    print("=" * 75)
    print("📊 STUDENT TRANSFORMER PARAMETER BREAKDOWN REPORT (STANDARD BAND: 25-50M)")
    print("=" * 75)
    print(f"Model Configuration: {config_path}")
    print(f"Architecture:        {model.config.architecture} (Layers={model.config.n_layers}, Heads={model.config.n_heads}, d_model={model.config.d_model}, d_ff={model.config.d_ff})")
    print(f"Vocab Size:          {model.config.vocab_size:,} ({'Tied with LM Head' if model.config.tie_embeddings else 'Untied'})")
    print(f"Position Encoding:   {model.config.positional_encoding.upper()}")
    print(f"Activation:          {model.config.activation.upper()}")
    print(f"Normalization:       {model.config.norm_type.upper()}")
    print("-" * 75)
    print(f"• Total Parameters:          {counts['total_parameters']:,} ({total_m:.2f}M)")
    print(f"• Unique Parameters:         {counts['unique_parameters']:,} ({unique_m:.2f}M)")
    print(f"• Trainable Parameters:      {counts['trainable_parameters']:,} ({trainable_m:.2f}M)")
    print(f"• Non-Embedding Parameters:  {counts['non_embedding_parameters']:,} ({non_embed_m:.2f}M)")
    print("-" * 75)
    print("PER-MODULE DETAILED BREAKDOWN:")
    print(f"{'Module / Layer':<28} | {'Parameters':<14} | {'% of Total':<10}")
    print("-" * 75)

    rows = []
    for mod_name, param_count in counts["module_breakdown"].items():
        pct = (param_count / counts["total_parameters"]) * 100.0 if counts["total_parameters"] > 0 else 0.0
        print(f"{mod_name:<28} | {param_count:>12,} | {pct:>8.2f}%")
        rows.append({"module": mod_name, "parameters": param_count, "percent_total": round(pct, 2)})

    print("=" * 75)
    in_standard_band = (25.0 <= total_m <= 50.0)
    if in_standard_band:
        print("✅ COMPLIANCE: Model strictly falls within the STANDARD BAND (25M–50M parameters).")
    else:
        print(f"⚠️ OUT OF BOUNDS: Model ({total_m:.2f}M) is outside the 25M–50M Standard Band.")
    print("=" * 75)

    # Save to CSV
    tables_dir = REPO_ROOT / "reports" / "tables"
    tables_dir.mkdir(parents=True, exist_ok=True)
    csv_path = tables_dir / "parameter_breakdown.csv"
    with open(csv_path, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["module", "parameters", "percent_total"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved CSV breakdown to: {csv_path}")

    # Save random initialization evidence (Rule 2)
    evidence_path = REPO_ROOT / "artifacts" / "checkpoints" / "init_evidence.json"
    evidence = model.save_init_evidence(evidence_path)
    print(f"Saved initialization evidence to: {evidence_path}")
    print(f"  • Init Seed: {evidence['initialization_seed']}")
    print(f"  • Config SHA256: {evidence['config_sha256'][:16]}...")
    print(f"  • First Checkpoint SHA256: {evidence['first_checkpoint_sha256'][:16]}...")

    return 0 if in_standard_band else 1


if __name__ == "__main__":
    sys.exit(main())

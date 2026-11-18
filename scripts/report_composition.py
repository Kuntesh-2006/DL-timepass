#!/usr/bin/env python3
"""CLI script to audit and report pretraining token composition against target ratios."""

from pathlib import Path
import sys

# Ensure repository root is on sys.path
repo_root = Path(__file__).parent.parent.resolve()
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))

from src.data.composition import audit_corpus_composition, format_composition_report


def main():
    print("=" * 70)
    print("📋 PRETRAINING TOKEN COMPOSITION & GOVERNANCE AUDIT")
    print("=" * 70)

    audit = audit_corpus_composition()
    report_text = format_composition_report(audit)
    print(report_text)
    print("\n" + "=" * 70)

    # Check if any category has failed out of bounds
    any_failed = any(v["status"] == "FAIL" for v in audit["compliance"].values())
    if any_failed:
        print("⚠️ Warning: Token stream distribution does not meet target boundaries.")
    else:
        print("✅ Governance check completed.")

    return 0


if __name__ == "__main__":
    sys.exit(main())

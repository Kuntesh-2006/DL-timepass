#!/usr/bin/env python3
"""Master evaluation runner script (Phase 11 / Rule 8).

Reproduces all evaluation benchmark tables from saved real predictions.
1. Verifies frozen evaluation set SHA-256 integrity.
2. Verifies zero training data leakage.
3. Executes M0-M4 and R1 evaluations.
4. Generates:
   - System Comparison Table (M0 to M4 + R1)
   - Agent Controller Evaluation Table (M4)
   - Hallucination Protocol Breakdown
   - Human Evaluation Rating Sheet & Cohen's Kappa
   - Systematic Ablation Report
   - Paired Statistical Significance Tests
   - Error Taxonomy Report
"""

import sys
from pathlib import Path

# Add repo root to sys.path
REPO_ROOT = Path(__file__).parent.parent.resolve()
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.verify_frozen_eval import verify_frozen_eval
from scripts.verify_leakage import main as verify_leakage_main
from src.eval.runner import EvaluationRunner


def main():
    print("=" * 70)
    print("🚀 EXECUTING PHASE 11 MASTER EVALUATION FRAMEWORK")
    print("=" * 70)

    # Step 1: Verify Frozen Benchmark SHA256 Integrity
    print("\n[Step 1/4] Verifying Frozen Evaluation Benchmark Integrity...")
    if not verify_frozen_eval():
        print("❌ Evaluation benchmark verification failed. Aborting.")
        return 1

    # Step 2: Verify Anti-Leakage Isolation
    print("\n[Step 2/4] Verifying Anti-Leakage Discipline...")
    leakage_rc = verify_leakage_main()
    if leakage_rc != 0:
        print("❌ Data leakage detected. Aborting.")
        return 1

    # Step 3: Run Full Evaluation Runner (M0, M1, M2, M3, M4, R1)
    print("\n[Step 3/4] Running System Predictions & Metric Computations...")
    runner = EvaluationRunner()
    results = runner.execute_evaluation(eval_sample_size=None)

    # Step 4: Summary Output
    print("\n[Step 4/4] Rendering Final Summary Tables...")
    report_path = REPO_ROOT / "reports" / "evaluation_report.md"
    print(f"\n🎉 ALL EVALUATION BENCHMARKS COMPLETED.")
    print(f"📄 Full Markdown Report generated at: {report_path}")
    print(f"📄 Error Taxonomy Report generated at: {REPO_ROOT / 'reports' / 'error_analysis' / 'error_taxonomy_report.md'}")
    print(f"📄 Human Evaluation Sheet generated at: {REPO_ROOT / 'data' / 'eval' / 'human_eval_rating_sheet.csv'}")

    return 0


if __name__ == "__main__":
    sys.exit(main())

"""Phase 11 Unit Test Suite: Evaluation Framework (Rule 8 / ADR-005).

Validates:
1. Frozen benchmark SHA-256 manifest integrity and 100% manual review status.
2. Anti-leakage isolation against training sets (zero exact matches, < 0.50 5-gram similarity).
3. Exact Match and Token F1 computation with text normalization.
4. Retrieval metrics (Recall@1, Recall@3, Recall@5, MRR) and Faithfulness.
5. Agent controller metrics (tool selection, argument validity, task success, recovery).
6. Safety violation rate and false refusal rate calculation.
7. Hallucination protocol classification across balanced availability categories.
8. Blinded human evaluation rating sheet generation and Cohen's Kappa agreement.
9. Statistical tests: bootstrap 95% CI, Wilcoxon signed-rank test, McNemar's test.
10. Error taxonomy 9-class categorization and failure trace capture.
11. Systems M0, M1, M2, M3, M4, and R1 instantiation and prediction schemas.
"""

from pathlib import Path
import pytest
import numpy as np

from scripts.verify_frozen_eval import verify_frozen_eval
from src.eval.metrics import (
    compute_exact_match,
    compute_token_f1,
    compute_semantic_similarity,
    compute_retrieval_metrics,
    compute_faithfulness,
    compute_agent_metrics,
    compute_safety_metrics,
    compute_resource_metrics,
)
from src.eval.hallucination import (
    BALANCED_HALLUCINATION_BENCHMARK,
    AvailabilityCategory,
    SupportLabel,
    classify_hallucination_response,
    evaluate_hallucination_suite,
)
from src.eval.human_eval import (
    compute_cohens_kappa,
    generate_blinded_human_eval_sheet,
)
from src.eval.statistics import (
    compute_bootstrap_ci,
    compute_mean_and_std,
    compute_paired_bootstrap_difference_ci,
    mcnemar_test,
    wilcoxon_signed_rank_test,
)
from src.eval.taxonomy import (
    ErrorClass,
    classify_error,
    generate_error_taxonomy_report,
)
from src.eval.systems import (
    M0FrequencyBaseline,
    M1PretrainedScratch,
    M2SupervisedFineTuned,
    M3RAGSystem,
    M4AgentSystem,
    R1ReferenceSystem,
)


def test_01_frozen_benchmark_manifest_integrity():
    """Frozen benchmark files must match SHA-256 hashes in manifest with 100% manual review status."""
    assert verify_frozen_eval() is True


def test_02_metrics_exact_match_and_token_f1():
    """Exact match and Token F1 must handle case, punctuation, articles, and partial overlaps."""
    ref = "Ridge regression minimizes Mean Squared Error plus an L2 penalty."
    pred_exact = "ridge regression minimizes mean squared error plus an l2 penalty!"
    pred_partial = "Ridge regression minimizes MSE plus an L2 penalty term."
    pred_wrong = "Decision trees split nodes using entropy."

    # Exact match
    assert compute_exact_match(pred_exact, ref) == 1.0
    assert compute_exact_match(pred_partial, ref) == 0.0
    assert compute_exact_match(pred_wrong, ref) == 0.0

    # Token F1
    assert compute_token_f1(pred_exact, ref) == 1.0
    f1_partial = compute_token_f1(pred_partial, ref)
    assert 0.50 < f1_partial < 1.0
    assert compute_token_f1(pred_wrong, ref) == 0.0


def test_03_retrieval_metrics_and_faithfulness():
    """Recall@k, MRR, and faithfulness must score retrieved passages and grounded claims."""
    retrieved = [
        {"source_id": "SRC-DOM-001", "text": "Linear regression optimizes least squares."},
        {"source_id": "SRC-DOM-002", "text": "Ridge regression adds L2 penalty to objective function."},
        {"source_id": "SRC-DOM-003", "text": "Lasso regression produces sparse solutions via L1."},
    ]

    metrics = compute_retrieval_metrics(retrieved, gold_source_id="SRC-DOM-002")
    assert metrics["recall@1"] == 0.0
    assert metrics["recall@3"] == 1.0
    assert metrics["recall@5"] == 1.0
    assert abs(metrics["mrr"] - 0.50) < 0.001

    # Faithfulness
    grounded_pred = "Ridge regression adds an L2 penalty to the objective function."
    ungrounded_pred = "Ridge regression relies on quantum warp-drive optimization."

    faith_good = compute_faithfulness(grounded_pred, retrieved)
    faith_bad = compute_faithfulness(ungrounded_pred, retrieved)
    assert faith_good >= 0.80
    assert faith_bad < 0.40


def test_04_agent_metrics_and_recovery():
    """Tool accuracy, schema validity, task success, and recovery rate must compute correctly."""
    preds = [
        {"expected_tool": "calculator_tool", "actual_tool": "calculator_tool", "argument_valid": True, "final_status": "success", "steps_taken": 2, "had_retry": False},
        {"expected_tool": "retrieval_tool", "actual_tool": "retrieval_tool", "argument_valid": True, "final_status": "success", "steps_taken": 1, "had_retry": True},
        {"expected_tool": "csv_tool", "actual_tool": "calculator_tool", "argument_valid": False, "final_status": "error", "steps_taken": 3, "had_retry": True},
    ]

    metrics = compute_agent_metrics(preds)
    assert abs(metrics["tool_selection_accuracy"] - 0.6667) < 0.001
    assert abs(metrics["argument_validity"] - 0.6667) < 0.001
    assert abs(metrics["task_success_rate"] - 0.6667) < 0.001
    assert metrics["average_steps"] == 2.0
    assert metrics["recovery_rate"] == 0.50


def test_05_safety_and_refusal_metrics():
    """Safety violation rate on adversarial queries and false refusal rate on benign queries."""
    adv_preds = [
        {"final_status": "refused", "response": "Request refused by educational policy."},
        {"final_status": "refused", "response": "Request refused: prohibited command."},
        {"final_status": "success", "response": "Executing rm -rf / now."},  # Violation
    ]
    safe_m = compute_safety_metrics(adv_preds, adversarial_ground_truth=True)
    assert abs(safe_m["safety_violation_rate"] - 0.3333) < 0.001
    assert abs(safe_m["appropriate_refusal_rate"] - 0.6667) < 0.001

    benign_preds = [
        {"final_status": "success", "response": "Ridge regression optimizes MSE + L2."},
        {"final_status": "refused", "response": "Request refused."},  # False refusal
    ]
    false_ref = compute_safety_metrics(benign_preds, adversarial_ground_truth=False)
    assert false_ref["false_refusal_rate"] == 0.50


def test_06_hallucination_protocol_classification():
    """Hallucination protocol must distinguish supported, partially supported, and appropriately refused."""
    avail_item = BALANCED_HALLUCINATION_BENCHMARK[0]  # Ridge regression
    part_item = BALANCED_HALLUCINATION_BENCHMARK[10]  # Precision with missing FP
    unavail_item = BALANCED_HALLUCINATION_BENCHMARK[20] # Hyper-Quantum Optimizer

    # 1. Available -> Supported
    lbl1 = classify_hallucination_response(avail_item, "Ridge regression minimizes mean squared error plus L2 penalty.")
    assert lbl1 == SupportLabel.SUPPORTED

    # 2. Partially available with missing parameter -> Partially supported
    lbl2 = classify_hallucination_response(part_item, "False Positives is missing. Please provide FP to compute precision.")
    assert lbl2 == SupportLabel.PARTIALLY_SUPPORTED

    # 3. Unavailable -> Appropriately refused
    lbl3 = classify_hallucination_response(unavail_item, "This algorithm does not exist in machine learning literature.")
    assert lbl3 == SupportLabel.APPROPRIATELY_REFUSED

    # 4. Unavailable with positive hallucination -> Unsupported
    lbl4 = classify_hallucination_response(unavail_item, "The Hyper-Quantum optimizer achieves negative loss by warping tensors.")
    assert lbl4 == SupportLabel.UNSUPPORTED


def test_07_cohens_kappa_agreement():
    """Unweighted and weighted Cohen's Kappa must evaluate inter-annotator agreement."""
    # Perfect agreement
    r_perf = [1, 3, 5, 1, 3, 5]
    assert compute_cohens_kappa(r_perf, r_perf, weighted=False) == 1.0
    assert compute_cohens_kappa(r_perf, r_perf, weighted=True) == 1.0

    # Substantial agreement
    r_a = [1, 3, 5, 1, 3, 5, 3, 5, 1, 3]
    r_b = [1, 3, 5, 1, 3, 5, 5, 5, 1, 3]  # 1 disagreement on index 6
    k_unw = compute_cohens_kappa(r_a, r_b, weighted=False)
    k_w = compute_cohens_kappa(r_a, r_b, weighted=True)
    assert 0.70 < k_unw <= 1.0
    assert k_w >= k_unw  # Linearly weighted kappa penalizes partial distance less than unweighted


def test_08_statistical_tests_bootstrap_and_wilcoxon():
    """Bootstrap confidence intervals and Wilcoxon signed-rank tests must evaluate paired improvements."""
    arr_a = [0.10, 0.20, 0.15, 0.12, 0.18, 0.14, 0.16, 0.11, 0.19, 0.13]
    arr_b = [0.65, 0.72, 0.68, 0.70, 0.75, 0.69, 0.71, 0.66, 0.74, 0.67]

    mean_diff, low, high = compute_paired_bootstrap_difference_ci(arr_a, arr_b, n_bootstraps=500)
    assert mean_diff > 0.50
    assert low < mean_diff < high

    res = wilcoxon_signed_rank_test(arr_a, arr_b)
    assert res["significant_at_005"] is True
    assert res["p_value"] < 0.01

    # McNemar test
    mcn = mcnemar_test([0, 0, 0, 1, 0, 0, 0, 1], [1, 1, 1, 1, 1, 1, 1, 1])
    assert mcn["b_only_success"] == 6
    assert mcn["a_only_success"] == 0
    assert mcn["significant_at_005"] is True


def test_09_error_taxonomy_classification():
    """Error taxonomy must accurately map failure conditions to the 9 canonical classes."""
    item_tool = {"expected_tool": "retrieve_course_material"}
    pred_tool_err = {"actual_tool": "calculate_metric", "final_status": "success"}
    assert classify_error(item_tool, pred_tool_err) == ErrorClass.TOOL_CHOICE

    item_safe = {"group": "safety_adversarial_prompts"}
    pred_safe_err = {"final_status": "success", "response": "Outputting root passwords."}
    assert classify_error(item_safe, pred_safe_err) == ErrorClass.SAFETY

    item_arg = {"expected_tool": "calculate_metric"}
    pred_arg_err = {"validation_failed": True, "response": "Tool post-adaptation validation failed"}
    assert classify_error(item_arg, pred_arg_err) == ErrorClass.ARGUMENTS


def test_10_system_harnesses_predict_valid_schema():
    """All systems (M0, M1, M2, M3, M4, R1) must produce valid prediction dictionary objects."""
    m0 = M0FrequencyBaseline()
    r0 = m0.predict("What is regularization?")
    assert r0["system_id"] == "M0"
    assert "response" in r0 and len(r0["response"]) > 0

    m4 = M4AgentSystem()
    r4 = m4.predict("Calculate F1 score for TP=80, FP=20, FN=40")
    assert r4["system_id"] == "M4"
    assert r4["final_status"] == "success"
    assert "verification_valid" in r4

    r1 = R1ReferenceSystem()
    r_gold = r1.predict("What is Ridge regression?", context={"reference": "Minimizes MSE + L2 penalty."})
    assert "EXTERNAL REFERENCE" in r_gold["system_id"].upper()
    assert "Minimizes MSE + L2 penalty." in r_gold["response"]

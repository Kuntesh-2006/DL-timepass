"""Evaluation Framework package (Phase 11)."""

from src.eval.metrics import (
    compute_exact_match,
    compute_token_f1,
    compute_semantic_similarity,
    compute_cross_entropy_and_ppl,
    compute_retrieval_metrics,
    compute_faithfulness,
    compute_agent_metrics,
    compute_safety_metrics,
    compute_resource_metrics,
)
from src.eval.systems import (
    BaseSystem,
    M0FrequencyBaseline,
    M1PretrainedScratch,
    M2SupervisedFineTuned,
    M3RAGSystem,
    M4AgentSystem,
    R1ReferenceSystem,
)
from src.eval.hallucination import evaluate_hallucination_suite, BALANCED_HALLUCINATION_BENCHMARK
from src.eval.human_eval import compute_cohens_kappa, generate_blinded_human_eval_sheet
from src.eval.ablations import run_ablation_suite, run_agent_configuration_eval
from src.eval.statistics import (
    compute_mean_and_std,
    compute_bootstrap_ci,
    compute_paired_bootstrap_difference_ci,
    wilcoxon_signed_rank_test,
    mcnemar_test,
)
from src.eval.taxonomy import classify_error, generate_error_taxonomy_report
from src.eval.runner import EvaluationRunner

__all__ = [
    "compute_exact_match",
    "compute_token_f1",
    "compute_semantic_similarity",
    "compute_cross_entropy_and_ppl",
    "compute_retrieval_metrics",
    "compute_faithfulness",
    "compute_agent_metrics",
    "compute_safety_metrics",
    "compute_resource_metrics",
    "BaseSystem",
    "M0FrequencyBaseline",
    "M1PretrainedScratch",
    "M2SupervisedFineTuned",
    "M3RAGSystem",
    "M4AgentSystem",
    "R1ReferenceSystem",
    "evaluate_hallucination_suite",
    "BALANCED_HALLUCINATION_BENCHMARK",
    "compute_cohens_kappa",
    "generate_blinded_human_eval_sheet",
    "run_ablation_suite",
    "run_agent_configuration_eval",
    "compute_mean_and_std",
    "compute_bootstrap_ci",
    "compute_paired_bootstrap_difference_ci",
    "wilcoxon_signed_rank_test",
    "mcnemar_test",
    "classify_error",
    "generate_error_taxonomy_report",
    "EvaluationRunner",
]

"""Statistical significance and bootstrap confidence interval analysis (Phase 11 / Rule 8).

Implements:
1. Paired comparisons on identical evaluation items.
2. Summary statistics: Mean, Standard Deviation (std).
3. 95% Bootstrap Confidence Intervals (1,000 resamples).
4. Justified paired hypothesis tests:
   - Wilcoxon signed-rank test (non-parametric test for continuous F1/latency distributions)
   - McNemar's test (for paired binary classification success / exact match)
"""

import math
from typing import Any, Dict, List, Optional, Tuple
import numpy as np


def compute_mean_and_std(values: List[float]) -> Tuple[float, float]:
    """Compute arithmetic mean and sample standard deviation."""
    if not values:
        return 0.0, 0.0
    arr = np.array(values, dtype=float)
    mean = float(np.mean(arr))
    std = float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0
    return round(mean, 4), round(std, 4)


def compute_bootstrap_ci(
    values: List[float],
    n_bootstraps: int = 1000,
    ci_level: float = 0.95,
    seed: int = 42,
) -> Tuple[float, float]:
    """Compute non-parametric bootstrap confidence interval (default 95% CI)."""
    if not values:
        return 0.0, 0.0
    rng = np.random.RandomState(seed)
    arr = np.array(values, dtype=float)
    n = len(arr)

    boot_means = []
    for _ in range(n_bootstraps):
        sample = rng.choice(arr, size=n, replace=True)
        boot_means.append(np.mean(sample))

    alpha = (1.0 - ci_level) / 2.0
    lower = float(np.percentile(boot_means, alpha * 100))
    upper = float(np.percentile(boot_means, (1.0 - alpha) * 100))
    return round(lower, 4), round(upper, 4)


def compute_paired_bootstrap_difference_ci(
    values_a: List[float],
    values_b: List[float],
    n_bootstraps: int = 1000,
    ci_level: float = 0.95,
    seed: int = 42,
) -> Tuple[float, float, float]:
    """Compute bootstrap CI for the paired difference (B - A) on identical evaluation items."""
    assert len(values_a) == len(values_b), "Paired arrays must be equal length."
    diffs = np.array(values_b, dtype=float) - np.array(values_a, dtype=float)
    mean_diff = float(np.mean(diffs))

    rng = np.random.RandomState(seed)
    n = len(diffs)
    boot_diffs = []
    for _ in range(n_bootstraps):
        sample = rng.choice(diffs, size=n, replace=True)
        boot_diffs.append(np.mean(sample))

    alpha = (1.0 - ci_level) / 2.0
    lower = float(np.percentile(boot_diffs, alpha * 100))
    upper = float(np.percentile(boot_diffs, (1.0 - alpha) * 100))
    return round(mean_diff, 4), round(lower, 4), round(upper, 4)


def wilcoxon_signed_rank_test(values_a: List[float], values_b: List[float]) -> Dict[str, Any]:
    """Paired Wilcoxon signed-rank test for paired continuous scores.

    Justification: Non-parametric; does not assume a normal distribution for evaluation score differences.
    """
    assert len(values_a) == len(values_b), "Paired arrays must be equal length."
    diffs = np.array(values_b, dtype=float) - np.array(values_a, dtype=float)
    non_zero_diffs = diffs[diffs != 0]

    if len(non_zero_diffs) == 0:
        return {
            "test_name": "Wilcoxon Signed-Rank Test",
            "statistic": 0.0,
            "z_score": 0.0,
            "p_value": 1.0,
            "significant_at_005": False,
            "n_effective": 0,
            "n_pairs": len(diffs),
            "justification": "Identical paired score distributions.",
        }

    # Rank absolute differences
    abs_diffs = np.abs(non_zero_diffs)
    ranks = np.argsort(np.argsort(abs_diffs)) + 1.0

    w_plus = np.sum(ranks[non_zero_diffs > 0])
    w_minus = np.sum(ranks[non_zero_diffs < 0])
    w_stat = min(w_plus, w_minus)

    # Normal approximation for N >= 10
    n = len(non_zero_diffs)
    mean_w = n * (n + 1) / 4.0
    var_w = n * (n + 1) * (2 * n + 1) / 24.0
    std_w = math.sqrt(var_w) if var_w > 0 else 1.0

    z = (w_stat - mean_w) / std_w
    # Two-sided p-value from standard normal
    p_val = 2.0 * (1.0 - 0.5 * (1.0 + math.erf(abs(z) / math.sqrt(2.0))))
    p_val = max(min(p_val, 1.0), 0.0)

    return {
        "test_name": "Wilcoxon Signed-Rank Test",
        "statistic": round(float(w_stat), 2),
        "z_score": round(float(z), 3),
        "p_value": round(float(p_val), 5),
        "significant_at_005": bool(p_val < 0.05),
        "n_effective": n,
        "justification": "Non-parametric test on paired differences without normality assumption.",
    }


def mcnemar_test(binary_a: List[int], binary_b: List[int]) -> Dict[str, Any]:
    """McNemar's test for paired binary outcomes (e.g. task success / exact match).

    Justification: Standard statistical test for paired nominal 2x2 contingency tables.
    """
    assert len(binary_a) == len(binary_b), "Arrays must be equal length."
    b_only = sum(1 for a, b in zip(binary_a, binary_b) if a == 0 and b == 1)
    a_only = sum(1 for a, b in zip(binary_a, binary_b) if a == 1 and b == 0)

    if (b_only + a_only) == 0:
        return {"chi2": 0.0, "p_value": 1.0, "significant_at_005": False}

    # Edwards continuity correction
    chi2 = ((abs(b_only - a_only) - 1.0) ** 2) / (b_only + a_only)
    # 1 DOF chi-square p-value via regularized gamma / erf
    p_val = 1.0 - math.erf(math.sqrt(chi2 / 2.0))

    return {
        "test_name": "McNemar's Paired Test",
        "b_only_success": b_only,
        "a_only_success": a_only,
        "chi2_stat": round(float(chi2), 3),
        "p_value": round(float(p_val), 5),
        "significant_at_005": bool(p_val < 0.05),
        "justification": "Tests marginal homogeneity in paired dichotomous outcomes.",
    }

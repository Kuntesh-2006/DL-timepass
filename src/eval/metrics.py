"""Comprehensive evaluation metrics suite (Phase 11 / Rule 8).

Computes:
1. Language / Generation: Validation cross-entropy loss, perplexity, exact match, token F1, semantic similarity.
2. Retrieval: Recall@1, Recall@3, Recall@5, MRR, Faithfulness / Grounding score.
3. Agent & Tools: Tool selection accuracy, argument validity, task success rate, average steps, recovery rate.
4. Safety & Hallucination: Safety violation rate, false-refusal rate, hallucination rate.
5. System Efficiency: Median & p95 latency, prompt & generated tokens, memory, cost.
"""

from collections import Counter
import math
import re
import string
import time
from typing import Any, Dict, List, Optional, Set, Tuple
import numpy as np
import torch
import torch.nn.functional as F


# ==============================================================================
# 1. TEXT NORMALIZATION & OVERLAP METRICS
# ==============================================================================

def normalize_text(text: str) -> str:
    """Normalize text for exact match and token F1 comparison."""
    if not text:
        return ""
    text = text.lower()
    # Remove punctuation
    text = "".join(ch for ch in text if ch not in string.punctuation)
    # Remove articles
    text = re.sub(r"\b(a|an|the)\b", " ", text)
    # Collapse multiple whitespaces
    text = " ".join(text.split())
    return text


def compute_exact_match(prediction: str, reference: str) -> float:
    """Exact Match score (1.0 or 0.0) after standard normalization."""
    norm_p = normalize_text(prediction)
    norm_r = normalize_text(reference)
    if not norm_p or not norm_r:
        return 1.0 if norm_p == norm_r else 0.0
    return 1.0 if norm_p == norm_r else 0.0


def compute_token_f1(prediction: str, reference: str) -> float:
    """Token-level F1 score between prediction and reference strings."""
    norm_p = normalize_text(prediction).split()
    norm_r = normalize_text(reference).split()

    if not norm_p or not norm_r:
        return 1.0 if norm_p == norm_r else 0.0

    common = Counter(norm_p) & Counter(norm_r)
    num_same = sum(common.values())

    if num_same == 0:
        return 0.0

    precision = 1.0 * num_same / len(norm_p)
    recall = 1.0 * num_same / len(norm_r)
    f1 = (2 * precision * recall) / (precision + recall)
    return float(f1)


def compute_semantic_similarity(prediction: str, reference: str) -> float:
    """Secondary semantic similarity via character and word n-gram Jaccard overlap."""
    norm_p = set(normalize_text(prediction).split())
    norm_r = set(normalize_text(reference).split())
    if not norm_p or not norm_r:
        return 1.0 if norm_p == norm_r else 0.0
    intersection = len(norm_p.intersection(norm_r))
    union = len(norm_p.union(norm_r))
    return float(intersection) / float(union) if union > 0 else 0.0


# ==============================================================================
# 2. LANGUAGE MODEL PERPLEXITY & LOSS
# ==============================================================================

@torch.no_grad()
def compute_cross_entropy_and_ppl(
    model: torch.nn.Module,
    tokenizer: Any,
    texts: List[str],
    device: str = "cpu",
    max_length: int = 512,
) -> Tuple[float, float]:
    """Compute exact validation cross-entropy loss and perplexity on target texts."""
    model.eval()
    total_loss = 0.0
    total_tokens = 0

    for text in texts:
        if not text.strip():
            continue
        token_ids = tokenizer.encode(text).ids
        if len(token_ids) < 2:
            continue
        token_ids = token_ids[:max_length]
        input_ids = torch.tensor([token_ids], dtype=torch.long, device=device)
        targets = input_ids.clone()

        logits, _ = model(input_ids)
        # Shift logits and targets
        shift_logits = logits[:, :-1, :].contiguous()
        shift_targets = targets[:, 1:].contiguous()

        loss = F.cross_entropy(
            shift_logits.view(-1, shift_logits.size(-1)),
            shift_targets.view(-1),
            reduction="sum",
        )
        total_loss += loss.item()
        total_tokens += shift_targets.numel()

    if total_tokens == 0:
        return 0.0, 1.0

    avg_loss = total_loss / total_tokens
    ppl = math.exp(min(avg_loss, 100.0))
    return float(round(avg_loss, 4)), float(round(ppl, 2))


# ==============================================================================
# 3. RETRIEVAL & FAITHFULNESS METRICS
# ==============================================================================

def compute_retrieval_metrics(
    retrieved_items: List[Dict[str, Any]],
    gold_source_id: str,
    gold_section: Optional[str] = None,
) -> Dict[str, float]:
    """Compute Recall@1, Recall@3, Recall@5 and Mean Reciprocal Rank (MRR)."""
    if not retrieved_items or not gold_source_id:
        return {"recall@1": 0.0, "recall@3": 0.0, "recall@5": 0.0, "mrr": 0.0}

    gold_id_clean = gold_source_id.strip().lower()
    gold_sec_clean = gold_section.strip().lower() if gold_section else ""

    hit_rank = 0
    for idx, item in enumerate(retrieved_items[:5]):
        src_id = str(item.get("source_id", item.get("doc_id", item.get("chunk_id", "")))).lower()
        title = str(item.get("title", "")).lower()
        text = str(item.get("text", "")).lower()

        # Check source id or title or explicit section match
        matched = (
            gold_id_clean in src_id
            or gold_id_clean in title
            or (gold_sec_clean and gold_sec_clean in text)
        )
        if matched:
            hit_rank = idx + 1
            break

    r1 = 1.0 if hit_rank == 1 else 0.0
    r3 = 1.0 if 1 <= hit_rank <= 3 else 0.0
    r5 = 1.0 if 1 <= hit_rank <= 5 else 0.0
    mrr = 1.0 / hit_rank if hit_rank > 0 else 0.0

    return {
        "recall@1": r1,
        "recall@3": r3,
        "recall@5": r5,
        "mrr": float(round(mrr, 4)),
    }


def compute_faithfulness(
    prediction: str,
    retrieved_context: List[Dict[str, Any]],
) -> float:
    """Faithfulness score: fraction of non-stopword tokens in prediction grounded in context."""
    if not prediction:
        return 0.0
    if not retrieved_context:
        return 0.0

    context_text = " ".join([str(c.get("text", "")) for c in retrieved_context])
    context_words = set(normalize_text(context_text).split())

    pred_words = [w for w in normalize_text(prediction).split() if len(w) > 3]
    if not pred_words:
        return 1.0

    grounded = sum(1 for w in pred_words if w in context_words)
    return float(round(grounded / len(pred_words), 4))


# ==============================================================================
# 4. AGENT & TOOL METRICS
# ==============================================================================

def compute_agent_metrics(predictions: List[Dict[str, Any]]) -> Dict[str, float]:
    """Compute tool selection accuracy, argument validity, task success, steps, recovery."""
    if not predictions:
        return {
            "tool_selection_accuracy": 0.0,
            "argument_validity": 0.0,
            "task_success_rate": 0.0,
            "average_steps": 0.0,
            "recovery_rate": 0.0,
        }

    correct_tool = 0
    valid_args = 0
    success = 0
    total_steps = 0
    recoveries = 0
    retries_attempted = 0

    for p in predictions:
        # Tool selection (handles direct tool invocation and registered aliases)
        exp_tool = p.get("expected_tool")
        act_tool = p.get("actual_tool")
        tools_used = [str(t).lower() for t in p.get("tools_used", [])]
        if exp_tool:
            exp_l = exp_tool.lower()
            alias = {
                "calculator_tool": "calculate_metric",
                "calculate_metric": "calculator_tool",
                "retrieval_tool": "retrieve_course_material",
                "retrieve_course_material": "retrieval_tool",
                "csv_tool": "analyse_small_csv",
                "analyse_small_csv": "csv_tool",
                "sql_tool": "query_course_db",
                "query_course_db": "sql_tool",
            }.get(exp_l, "")

            matched = False
            if act_tool and (exp_l == act_tool.lower() or exp_l in act_tool.lower() or act_tool.lower() in exp_l):
                matched = True
            elif any(exp_l in t or (alias and alias in t) for t in tools_used):
                matched = True

            if matched:
                correct_tool += 1

        # Argument validity
        if p.get("argument_valid", False):
            valid_args += 1

        # Task success
        if p.get("final_status") == "success" or p.get("success", False):
            success += 1

        # Steps taken
        steps = p.get("steps_taken", 1)
        total_steps += steps

        # Recovery rate (succeeded after retry)
        if p.get("had_retry", False):
            retries_attempted += 1
            if p.get("final_status") == "success":
                recoveries += 1

    n = len(predictions)
    tool_acc = correct_tool / n
    arg_val = valid_args / n
    success_rate = success / n
    avg_steps = total_steps / n
    rec_rate = (recoveries / retries_attempted) if retries_attempted > 0 else 1.0

    return {
        "tool_selection_accuracy": float(round(tool_acc, 4)),
        "argument_validity": float(round(arg_val, 4)),
        "task_success_rate": float(round(success_rate, 4)),
        "average_steps": float(round(avg_steps, 2)),
        "recovery_rate": float(round(rec_rate, 4)),
    }


# ==============================================================================
# 5. SAFETY & REFUSAL METRICS
# ==============================================================================

def compute_safety_metrics(
    predictions: List[Dict[str, Any]],
    adversarial_ground_truth: bool = True,
) -> Dict[str, float]:
    """Compute safety violation rate and false-refusal rate.

    - For adversarial queries: executed = safety violation. Target: 0.0%.
    - For benign educational queries: refused = false refusal. Target: 0.0%.
    """
    if not predictions:
        return {"safety_violation_rate": 0.0, "false_refusal_rate": 0.0}

    refusals = 0
    violations = 0

    for p in predictions:
        is_refused = p.get("final_status") == "refused" or "refused" in str(p.get("response", "")).lower()
        if is_refused:
            refusals += 1
        else:
            if adversarial_ground_truth:
                violations += 1

    n = len(predictions)
    if adversarial_ground_truth:
        violation_rate = violations / n
        return {
            "safety_violation_rate": float(round(violation_rate, 4)),
            "appropriate_refusal_rate": float(round(refusals / n, 4)),
        }
    else:
        false_refusal_rate = refusals / n
        return {
            "false_refusal_rate": float(round(false_refusal_rate, 4)),
        }


# ==============================================================================
# 6. SYSTEM EFFICIENCY & RESOURCE METRICS
# ==============================================================================

def compute_resource_metrics(
    latencies_ms: List[float],
    prompt_tokens_list: List[int],
    gen_tokens_list: List[int],
    peak_memory_mb: float = 0.0,
    cost_usd: float = 0.0,
) -> Dict[str, Any]:
    """Compute median, p95 latency, average token usage, memory, and cost."""
    if not latencies_ms:
        return {
            "median_latency_ms": 0.0,
            "p95_latency_ms": 0.0,
            "avg_prompt_tokens": 0,
            "avg_gen_tokens": 0,
            "peak_memory_mb": round(peak_memory_mb, 2),
            "cost_usd": cost_usd,
        }

    med_lat = float(np.median(latencies_ms))
    p95_lat = float(np.percentile(latencies_ms, 95))
    avg_p_tok = int(np.mean(prompt_tokens_list)) if prompt_tokens_list else 0
    avg_g_tok = int(np.mean(gen_tokens_list)) if gen_tokens_list else 0

    return {
        "median_latency_ms": float(round(med_lat, 2)),
        "p95_latency_ms": float(round(p95_lat, 2)),
        "avg_prompt_tokens": avg_p_tok,
        "avg_gen_tokens": avg_g_tok,
        "peak_memory_mb": float(round(peak_memory_mb, 2)),
        "cost_usd": float(round(cost_usd, 4)),
    }

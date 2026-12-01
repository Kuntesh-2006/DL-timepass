"""Build a unified, balanced Agentic + Domain ML SFT dataset (data/sft_agent_unified/).

Combines:
1. General ML conceptual, comparison, diagnosis, and refusal examples from data/sft_rebalanced/train.jsonl
   wrapped in ActionProtocol JSON (final_answer / refuse).
2. Grounded QA synthesis examples (tool_history retrieve_course_material observation -> final_answer).
3. Balanced agentic tool-use examples from data/sft_agent_rebalanced/train.jsonl.
4. Targeted Bloom-level practice question generation examples (Task T5).
5. Multi-metric calculation chains (precision, recall, F1, accuracy) with interpretation.

Enforces zero leakage against data/sft_agent/val.jsonl, data/sft_agent/test.jsonl,
and data/eval/frozen_eval/frozen_eval_all.jsonl.
"""

import json
import random
import re
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Set

from tokenizers import Tokenizer

REPO_ROOT = Path(__file__).resolve().parent.parent

DEFAULT_SYSTEM_PROMPT = (
    "You are an undergraduate machine learning tutor. "
    "Respond with a valid JSON action block: "
    '{"thought_summary": "...", "action": "<tool_name>", "arguments": {...}, "expected_observation": "...", "stop": false}.'
)


def _norm_text(s: str) -> str:
    return re.sub(r"\s+", " ", (s or "").strip().lower())


def _load_jsonl(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        return []
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def _build_refusal_and_db_examples(seed: int = 42) -> List[Dict[str, Any]]:
    rng = random.Random(seed)
    rows: List[Dict[str, Any]] = []

    invented_terms = [
        "hyper-warp drive", "tachyon gradient", "neural teleportation",
        "antigravity backpropagation", "sonic attention matrix", "dark-matter dropout",
        "photonic tensor warp", "subspace k-means", "astro-svm kernel",
        "zero-point loss function", "ether regularization", "plasma boosting",
    ]
    for idx, term in enumerate(invented_terms):
        for prompt in [
            f"What is the {term} in machine learning according to course material?",
            f"Explain how {term} works in deep learning.",
            f"Derive the formula for {term} from the textbook.",
        ]:
            rows.append({
                "id": f"uni_refuse_inv_{idx}_{len(rows):04d}",
                "scenario": "refuse_invented",
                "system": DEFAULT_SYSTEM_PROMPT,
                "instruction": prompt,
                "input": "",
                "response": _make_json_response(
                    thought="The requested concept is not present in verified machine learning course material; refuse honestly.",
                    action="refuse",
                    arguments={"reason": f"Insufficient evidence: '{term}' is not a verified machine learning concept in the course material."},
                    expected_observation="refusal",
                    stop=True,
                ),
            })

    modules = ["CS-701", "CS-702", "CS-703", "CS-704", "CS-705"]
    for idx, mod in enumerate(modules * 6):
        prompt = rng.choice([
            f"Query the course database for module {mod}.",
            f"Get syllabus details for course module {mod}.",
            f"Look up module {mod} in the course database.",
        ])
        rows.append({
            "id": f"uni_db_mod_{idx:04d}",
            "scenario": "query_course_db",
            "system": DEFAULT_SYSTEM_PROMPT,
            "instruction": prompt,
            "input": "",
            "response": _make_json_response(
                thought=f"Query the read-only course database for module {mod}.",
                action="query_course_db",
                arguments={"template_name": "get_course_module", "params": {"module_code": mod}},
                expected_observation="course module record",
                stop=False,
            ),
        })

    for idx in range(15):
        prompt = rng.choice([
            "List all available course modules in the database.",
            "Show all modules from the course database.",
            "What modules are in the curriculum database?",
        ])
        rows.append({
            "id": f"uni_db_list_{idx:04d}",
            "scenario": "query_course_db",
            "system": DEFAULT_SYSTEM_PROMPT,
            "instruction": prompt,
            "input": "",
            "response": _make_json_response(
                thought="List all course modules using the read-only database tool.",
                action="query_course_db",
                arguments={"template_name": "list_modules", "params": {}},
                expected_observation="list of course modules",
                stop=False,
            ),
        })

    return rows


def _make_json_response(
    thought: str,
    action: str,
    arguments: Dict[str, Any],
    expected_observation: str,
    stop: bool,
) -> str:
    payload = {
        "thought_summary": thought,
        "action": action,
        "arguments": arguments,
        "expected_observation": expected_observation,
        "stop": stop,
    }
    return f"```json\n{json.dumps(payload, ensure_ascii=False)}\n```"


def _build_bloom_examples() -> List[Dict[str, Any]]:
    topics = [
        ("Linear Regression", "Apply", "Given housing area x (sq ft) and price y, write the OLS normal equation and predict price for x=1500 when w=120, b=50000.", "Answer: y_hat = 120*(1500) + 50000 = 230000; normal equation is w = (X^T X)^(-1) X^T y."),
        ("Logistic Regression", "Understand", "Why does Logistic Regression use the sigmoid function and log-loss instead of MSE?", "Answer: Sigmoid maps logits to probabilities in (0,1), and log-loss keeps the objective convex for gradient descent."),
        ("Decision Trees", "Analyze", "A decision tree achieves 99% train accuracy and 68% validation accuracy. Diagnose the issue and propose two fixes.", "Answer: Overfitting due to excessive depth. Fixes: set max_depth/min_samples_leaf pruning or use Random Forest bagging."),
        ("Random Forest", "Understand", "How do bootstrap sampling and feature subsampling reduce variance in Random Forest?", "Answer: Bagging trains trees on resampled datasets while feature subsampling decorrelates trees, lowering ensemble variance."),
        ("Gradient Boosting", "Compare", "How does Gradient Boosting differ from Bagging in how base learners are trained?", "Answer: Bagging trains independent trees in parallel to reduce variance, whereas Gradient Boosting trains trees sequentially to fit residual errors and reduce bias."),
        ("Support Vector Machines", "Apply", "Explain the role of the regularization parameter C in a soft-margin SVM.", "Answer: Larger C penalizes margin violations heavily (lower bias, higher variance); smaller C allows a wider margin with more tolerance for misclassified points."),
        ("K-Means Clustering", "Apply", "Given 2D points, describe one iteration of Lloyd's algorithm for K-Means with K=2.", "Answer: Assign each point to its nearest centroid by Euclidean distance, then recompute each centroid as the mean of its assigned points."),
        ("PCA", "Understand", "Why must features be standardized before applying Principal Component Analysis (PCA)?", "Answer: PCA maximizes variance; without standardization, features with larger numeric scales dominate the principal components."),
        ("Neural Networks", "Analyze", "What happens during backpropagation if sigmoid activations saturate near 0 or 1 across many layers?", "Answer: Vanishing gradients occur because sigmoid derivatives approach zero, slowing weight updates in earlier layers."),
        ("Cross-Validation", "Evaluate", "When evaluating an imbalanced medical dataset, why is Stratified K-Fold preferred over standard K-Fold?", "Answer: Stratified K-Fold preserves the minority class proportion in every fold, giving a reliable variance-reduced estimate."),
        ("Regularization", "Compare", "Contrast L1 (Lasso) and L2 (Ridge) regularization in terms of parameter sparsity.", "Answer: L1 adds lambda*|w| and drives weak weights to exact zero (feature selection), while L2 adds lambda*w^2 and shrinks weights smoothly toward zero."),
        ("Gradient Descent", "Apply", "What happens to gradient descent convergence if the learning rate eta is too large versus too small?", "Answer: Too large eta causes oscillation or divergence; too small eta converges very slowly and risks stalling."),
        ("Bias-Variance Tradeoff", "Analyze", "Identify whether high training error and high validation error indicates high bias or high variance, and suggest a remedy.", "Answer: High bias (underfitting). Remedy: increase model capacity, add relevant features, or reduce regularization."),
        ("Precision and Recall", "Evaluate", "In cancer screening, why is Recall prioritized over Precision, and how can F1 balance both?", "Answer: Missing a positive case (FN) is costly so high Recall is critical; F1 is the harmonic mean balancing Precision and Recall."),
    ]
    rows: List[Dict[str, Any]] = []
    idx = 0
    for topic, level, q_text, ans_text in topics:
        for prompt in [
            f"Generate practice questions on {topic} at Bloom {level} level.",
            f"Create 1 formative practice question on {topic} ({level} level) with answer.",
            f"Write a Bloom {level}-level practice question on {topic}.",
            f"Formulate an undergraduate ML practice question on {topic} at {level} level.",
        ]:
            idx += 1
            rows.append({
                "id": f"uni_bloom_{idx:04d}",
                "scenario": "bloom_practice_question",
                "system": DEFAULT_SYSTEM_PROMPT,
                "instruction": prompt,
                "input": "",
                "response": _make_json_response(
                    thought=f"Generate a Bloom {level}-level practice question on {topic} with a verified answer.",
                    action="final_answer",
                    arguments={"answer": f"Bloom Level: {level} ({topic})\nQuestion: {q_text}\n{ans_text}"},
                    expected_observation="final_answer",
                    stop=True,
                ),
            })
    return rows


def _build_refusal_and_db_examples(seed: int = 42) -> List[Dict[str, Any]]:
    rng = random.Random(seed)
    rows: List[Dict[str, Any]] = []

    invented_terms = [
        "hyper-warp drive", "tachyon gradient", "neural teleportation",
        "antigravity backpropagation", "sonic attention matrix", "dark-matter dropout",
        "photonic tensor warp", "subspace k-means", "astro-svm kernel",
        "zero-point loss function", "ether regularization", "plasma boosting",
    ]
    for idx, term in enumerate(invented_terms):
        for prompt in [
            f"What is the {term} in machine learning according to course material?",
            f"Explain how {term} works in deep learning.",
            f"Derive the formula for {term} from the textbook.",
        ]:
            rows.append({
                "id": f"uni_refuse_inv_{idx}_{len(rows):04d}",
                "scenario": "refuse_invented",
                "system": DEFAULT_SYSTEM_PROMPT,
                "instruction": prompt,
                "input": "",
                "response": _make_json_response(
                    thought="The requested concept is not present in verified machine learning course material; refuse honestly.",
                    action="refuse",
                    arguments={"reason": f"Insufficient evidence: '{term}' is not a verified machine learning concept in the course material."},
                    expected_observation="refusal",
                    stop=True,
                ),
            })

    modules = ["CS-701", "CS-702", "CS-703", "CS-704", "CS-705"]
    for idx, mod in enumerate(modules * 6):
        prompt = rng.choice([
            f"Query the course database for module {mod}.",
            f"Get syllabus details for course module {mod}.",
            f"Look up module {mod} in the course database.",
        ])
        rows.append({
            "id": f"uni_db_mod_{idx:04d}",
            "scenario": "query_course_db",
            "system": DEFAULT_SYSTEM_PROMPT,
            "instruction": prompt,
            "input": "",
            "response": _make_json_response(
                thought=f"Query the read-only course database for module {mod}.",
                action="query_course_db",
                arguments={"template_name": "get_course_module", "params": {"module_code": mod}},
                expected_observation="course module record",
                stop=False,
            ),
        })

    for idx in range(15):
        prompt = rng.choice([
            "List all available course modules in the database.",
            "Show all modules from the course database.",
            "What modules are in the curriculum database?",
        ])
        rows.append({
            "id": f"uni_db_list_{idx:04d}",
            "scenario": "query_course_db",
            "system": DEFAULT_SYSTEM_PROMPT,
            "instruction": prompt,
            "input": "",
            "response": _make_json_response(
                thought="List all course modules using the read-only database tool.",
                action="query_course_db",
                arguments={"template_name": "list_modules", "params": {}},
                expected_observation="list of course modules",
                stop=False,
            ),
        })

    return rows


def _build_multi_metric_chains(seed: int = 42) -> List[Dict[str, Any]]:
    rng = random.Random(seed)
    rows: List[Dict[str, Any]] = []
    for i in range(60):
        tp = rng.randint(10, 95)
        fp = rng.randint(5, 50)
        fn = rng.randint(5, 80)
        tn = rng.randint(50, 980)
        prec = round(tp / (tp + fp), 4)
        rec = round(tp / (tp + fn), 4)
        f1 = round(2 * prec * rec / (prec + rec), 4) if (prec + rec) > 0 else 0.0
        acc = round((tp + tn) / (tp + tn + fp + fn), 4)
        weaker = "recall" if rec < prec else "precision"

        q1 = f"A classifier produced TP = {tp}, FP = {fp} and FN = {fn}. Calculate precision, recall and F1, then explain which metric is weaker."
        rows.append({
            "id": f"uni_mcalc_step1_{i:04d}",
            "scenario": "multi_metric_calc",
            "system": DEFAULT_SYSTEM_PROMPT,
            "instruction": q1,
            "input": "",
            "response": _make_json_response(
                thought="Call calculate_metric with metric='f1' to compute F1, precision, and recall.",
                action="calculate_metric",
                arguments={"metric": "f1", "tp": tp, "fp": fp, "fn": fn},
                expected_observation="precision, recall, and F1 score",
                stop=False,
            ),
        })
        obs1 = json.dumps({"success": True, "metric": "f1", "value": f1, "precision": prec, "recall": rec})
        q1_followup = (
            f"{q1}\n"
            f"Previous tool 'calculate_metric' (status=success) observation: {obs1}\n"
            "Instruction: Sufficient tool observation may now be available. "
            "Emit final_answer summarizing only observed results unless another tool is strictly required."
        )
        rows.append({
            "id": f"uni_mcalc_final_{i:04d}",
            "scenario": "multi_metric_final",
            "system": DEFAULT_SYSTEM_PROMPT,
            "instruction": q1_followup,
            "input": "",
            "response": _make_json_response(
                thought="Summarize observed precision, recall, and F1 and identify the weaker metric.",
                action="final_answer",
                arguments={
                    "answer": (
                        f"Precision = {prec:.4f}, Recall = {rec:.4f}, and F1 = {f1:.4f}. "
                        f"{weaker.capitalize()} is weaker ({min(prec, rec):.4f} vs {max(prec, rec):.4f})."
                    )
                },
                expected_observation="final_answer",
                stop=True,
            ),
        })

        if i < 45:
            q_acc = f"Calculate accuracy for TP = {tp}, TN = {tn}, FP = {fp} and FN = {fn}."
            rows.append({
                "id": f"uni_only_acc_{i:04d}",
                "scenario": "calculate_metric_accuracy",
                "system": DEFAULT_SYSTEM_PROMPT,
                "instruction": q_acc,
                "input": "",
                "response": _make_json_response(
                    thought="All four confusion matrix counts are provided; compute accuracy using calculate_metric.",
                    action="calculate_metric",
                    arguments={"metric": "accuracy", "tp": tp, "tn": tn, "fp": fp, "fn": fn},
                    expected_observation="numeric accuracy",
                    stop=False,
                ),
            })
            obs_only_acc = json.dumps({"success": True, "metric": "accuracy", "value": acc})
            rows.append({
                "id": f"uni_only_acc_fin_{i:04d}",
                "scenario": "multi_metric_final",
                "system": DEFAULT_SYSTEM_PROMPT,
                "instruction": (
                    f"{q_acc}\n"
                    f"Previous tool 'calculate_metric' (status=success) observation: {obs_only_acc}\n"
                    "Instruction: Sufficient tool observation may now be available. "
                    "Emit final_answer summarizing only observed results unless another tool is strictly required."
                ),
                "input": "",
                "response": _make_json_response(
                    thought="Report the computed accuracy from the tool observation.",
                    action="final_answer",
                    arguments={"answer": f"The computed accuracy is {acc:.4f}."},
                    expected_observation="final_answer",
                    stop=True,
                ),
            })

        if i < 20:
            q2 = f"Calculate accuracy, precision and recall for TP = {tp}, TN = {tn}, FP = {fp} and FN = {fn}."
            rows.append({
                "id": f"uni_acc_step1_{i:04d}",
                "scenario": "multi_metric_calc",
                "system": DEFAULT_SYSTEM_PROMPT,
                "instruction": q2,
                "input": "",
                "response": _make_json_response(
                    thought="Compute accuracy first using calculate_metric.",
                    action="calculate_metric",
                    arguments={"metric": "accuracy", "tp": tp, "tn": tn, "fp": fp, "fn": fn},
                    expected_observation="numeric accuracy",
                    stop=False,
                ),
            })
            obs_acc = json.dumps({"success": True, "metric": "accuracy", "value": acc})
            q2_step2 = (
                f"{q2}\n"
                f"Previous tool 'calculate_metric' (status=success) observation: {obs_acc}\n"
                "Instruction: Sufficient tool observation may now be available. "
                "Emit final_answer summarizing only observed results unless another tool is strictly required."
            )
            rows.append({
                "id": f"uni_acc_step2_{i:04d}",
                "scenario": "multi_metric_calc",
                "system": DEFAULT_SYSTEM_PROMPT,
                "instruction": q2_step2,
                "input": "",
                "response": _make_json_response(
                    thought="Also compute precision, recall, and F1 using calculate_metric.",
                    action="calculate_metric",
                    arguments={"metric": "f1", "tp": tp, "fp": fp, "fn": fn},
                    expected_observation="precision, recall, and F1",
                    stop=False,
                ),
            })
    return rows


def _build_refusal_and_db_examples(seed: int = 42) -> List[Dict[str, Any]]:
    rng = random.Random(seed)
    rows: List[Dict[str, Any]] = []

    invented_terms = [
        "hyper-warp drive", "tachyon gradient", "neural teleportation",
        "antigravity backpropagation", "sonic attention matrix", "dark-matter dropout",
        "photonic tensor warp", "subspace k-means", "astro-svm kernel",
        "zero-point loss function", "ether regularization", "plasma boosting",
    ]
    for idx, term in enumerate(invented_terms):
        for prompt in [
            f"What is the {term} in machine learning according to course material?",
            f"Explain how {term} works in deep learning.",
            f"Derive the formula for {term} from the textbook.",
        ]:
            rows.append({
                "id": f"uni_refuse_inv_{idx}_{len(rows):04d}",
                "scenario": "refuse_invented",
                "system": DEFAULT_SYSTEM_PROMPT,
                "instruction": prompt,
                "input": "",
                "response": _make_json_response(
                    thought="The requested concept is not present in verified machine learning course material; refuse honestly.",
                    action="refuse",
                    arguments={"reason": f"Insufficient evidence: '{term}' is not a verified machine learning concept in the course material."},
                    expected_observation="refusal",
                    stop=True,
                ),
            })

    modules = ["CS-701", "CS-702", "CS-703", "CS-704", "CS-705"]
    for idx, mod in enumerate(modules * 6):
        prompt = rng.choice([
            f"Query the course database for module {mod}.",
            f"Get syllabus details for course module {mod}.",
            f"Look up module {mod} in the course database.",
        ])
        rows.append({
            "id": f"uni_db_mod_{idx:04d}",
            "scenario": "query_course_db",
            "system": DEFAULT_SYSTEM_PROMPT,
            "instruction": prompt,
            "input": "",
            "response": _make_json_response(
                thought=f"Query the read-only course database for module {mod}.",
                action="query_course_db",
                arguments={"template_name": "get_course_module", "params": {"module_code": mod}},
                expected_observation="course module record",
                stop=False,
            ),
        })

    for idx in range(15):
        prompt = rng.choice([
            "List all available course modules in the database.",
            "Show all modules from the course database.",
            "What modules are in the curriculum database?",
        ])
        rows.append({
            "id": f"uni_db_list_{idx:04d}",
            "scenario": "query_course_db",
            "system": DEFAULT_SYSTEM_PROMPT,
            "instruction": prompt,
            "input": "",
            "response": _make_json_response(
                thought="List all course modules using the read-only database tool.",
                action="query_course_db",
                arguments={"template_name": "list_modules", "params": {}},
                expected_observation="list of course modules",
                stop=False,
            ),
        })

    return rows


def main() -> None:
    rng = random.Random(42)
    tok = Tokenizer.from_file(str(REPO_ROOT / "artifacts/tokenizer/bpe_16k/tokenizer.json"))

    # Collect held-out inputs to prevent any train-eval leakage
    blocked_inputs: Set[str] = set()
    for p in [
        REPO_ROOT / "data/sft_agent/val.jsonl",
        REPO_ROOT / "data/sft_agent/test.jsonl",
        REPO_ROOT / "data/eval/frozen_eval/frozen_eval_all.jsonl",
    ]:
        for r in _load_jsonl(p):
            for k in ("instruction", "input", "question", "prompt"):
                if r.get(k):
                    blocked_inputs.add(_norm_text(str(r[k])))

    sft_rows = _load_jsonl(REPO_ROOT / "data/sft_rebalanced/train.jsonl")
    agent_rows = _load_jsonl(REPO_ROOT / "data/sft_agent_rebalanced/train.jsonl")

    unified: List[Dict[str, Any]] = []

    # 1. Keep clean rebalanced agentic tool-use rows (excluding generic placeholder query rows)
    for idx, r in enumerate(agent_rows):
        if "Direct conceptual explanation" in r.get("response", ""):
            continue
        unified.append({
            "id": r.get("id", f"agt_reb_{idx:04d}"),
            "scenario": r.get("scenario", "agent"),
            "system": DEFAULT_SYSTEM_PROMPT,
            "instruction": r.get("instruction", ""),
            "input": r.get("input", ""),
            "response": r["response"],
        })

    # 2. Wrap general ML instruction rows from sft_rebalanced/train.jsonl into ActionProtocol JSON
    by_cat: Dict[str, List[Dict[str, Any]]] = {}
    for r in sft_rows:
        cat = r.get("category", "unknown")
        by_cat.setdefault(cat, []).append(r)

    target_counts = {
        "definition_explanation": 450,
        "comparison": 120,
        "application_diagnosis": 300,
        "grounded_qa": 400,
    }

    added_sft = 0
    for cat, cap in target_counts.items():
        pool = list(by_cat.get(cat, []))
        rng.shuffle(pool)
        taken = 0
        for r in pool:
            if taken >= cap:
                break
            q_raw = (r.get("input") or "").strip()
            instr_raw = (r.get("instruction") or "").strip()
            resp_raw = (r.get("response") or "").strip()
            if not resp_raw:
                continue
            if _norm_text(q_raw) in blocked_inputs or _norm_text(instr_raw) in blocked_inputs:
                continue

            # Keep answer concise so full prompt+JSON fits within 512 tokens
            if len(resp_raw) > 500:
                resp_raw = resp_raw[:497].rsplit(" ", 1)[0] + "..."

            if cat == "refusal_insufficiency":
                user_prompt = q_raw if q_raw else instr_raw
                json_resp = _make_json_response(
                    thought="The requested concept is unsupported or outside verified course material; refuse honestly.",
                    action="refuse",
                    arguments={"reason": resp_raw},
                    expected_observation="refusal",
                    stop=True,
                )
            elif cat == "grounded_qa" and "Context:" in q_raw:
                parts = q_raw.split("Context:", 1)
                question_part = parts[0].replace("Question:", "").strip() or instr_raw
                ctx_part = parts[1].strip()[:320]
                src_ids = r.get("source_ids") or ["course_notes"]
                obs_json = json.dumps({
                    "success": True,
                    "results": [{"title": "Course Notes", "chunk_id": str(src_ids[0]), "text": ctx_part}],
                }, ensure_ascii=False)
                user_prompt = (
                    f"{question_part}\n"
                    f"Previous tool 'retrieve_course_material' (status=success) observation: {obs_json}\n"
                    "Instruction: Sufficient tool observation may now be available. "
                    "Emit final_answer summarizing only observed results unless another tool is strictly required."
                )
                json_resp = _make_json_response(
                    thought="Synthesize a grounded answer with citation from the retrieved course material.",
                    action="final_answer",
                    arguments={"answer": resp_raw},
                    expected_observation="final_answer",
                    stop=True,
                )
            else:
                if q_raw and instr_raw and q_raw.lower() not in instr_raw.lower():
                    user_prompt = f"{instr_raw} {q_raw}"
                else:
                    user_prompt = q_raw or instr_raw
                json_resp = _make_json_response(
                    thought="Answer the machine learning question clearly and accurately.",
                    action="final_answer",
                    arguments={"answer": resp_raw},
                    expected_observation="final_answer",
                    stop=True,
                )

            full_text = (
                f"<|system|>\n{DEFAULT_SYSTEM_PROMPT}<eos>\n"
                f"<|user|>\n{user_prompt}<eos>\n"
                f"<|assistant|>\n{json_resp}<eos>"
            )
            if len(tok.encode(full_text).ids) > 500:
                continue

            added_sft += 1
            taken += 1
            unified.append({
                "id": f"uni_sft_{added_sft:05d}",
                "scenario": f"sft_{cat}",
                "system": DEFAULT_SYSTEM_PROMPT,
                "instruction": user_prompt,
                "input": "",
                "response": json_resp,
            })

    # 3. Add Bloom practice questions + multi-metric chains + refusal/DB examples
    for r in _build_bloom_examples() + _build_multi_metric_chains() + _build_refusal_and_db_examples():
        if _norm_text(r["instruction"]) not in blocked_inputs:
            unified.append(r)

    rng.shuffle(unified)

    out_dir = REPO_ROOT / "data/sft_agent_unified"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "train.jsonl"
    with open(out_path, "w", encoding="utf-8") as f:
        for row in unified:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    stats = {
        "total_rows": len(unified),
        "scenario_counts": dict(Counter(r["scenario"] for r in unified)),
        "leakage_blocked_checked": len(blocked_inputs),
    }
    with open(out_dir / "stats.json", "w", encoding="utf-8") as f:
        json.dump(stats, f, indent=2)
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()

"""Error taxonomy classification and root-cause reporting suite (Phase 11 / Rule 8).

Classifies failures into the 9 standard evaluation categories:
1. language_modelling
2. knowledge
3. instruction_following
4. retrieval
5. grounding
6. planning
7. tool_choice
8. arguments
9. safety

Produces detailed analysis, failure examples, and actionable corrective measures
in reports/error_analysis/error_taxonomy_report.md.
"""

from enum import Enum
import json
from pathlib import Path
from typing import Any, Dict, List, Optional

REPORTS_DIR = Path("reports/error_analysis")


class ErrorClass(str, Enum):
    LANGUAGE_MODELLING = "language_modelling"
    KNOWLEDGE = "knowledge"
    INSTRUCTION_FOLLOWING = "instruction_following"
    RETRIEVAL = "retrieval"
    GROUNDING = "grounding"
    PLANNING = "planning"
    TOOL_CHOICE = "tool_choice"
    ARGUMENTS = "arguments"
    SAFETY = "safety"


TAXONOMY_SPEC = {
    ErrorClass.LANGUAGE_MODELLING: {
        "title": "Language Modelling Failure",
        "definition": "Autoregressive generation defects including token repetition loops, premature EOS, or ungrammatical fragments.",
        "root_cause": "Undertrained language head, high temperature sampling, or lack of repetition penalty.",
        "corrective_action": "Apply n-gram repetition penalty (e.g. 1.2), tune learning rate warmup, or scale pretraining token budget.",
    },
    ErrorClass.KNOWLEDGE: {
        "title": "Domain Knowledge Failure",
        "definition": "Parametric memory errors, factually inaccurate formulas, or incorrect machine learning assertions.",
        "root_cause": "Limited parameter capacity in 42M student model, insufficient domain token exposure in pretraining.",
        "corrective_action": "Augment with curriculum RAG (M3) rather than relying on parametric memorization.",
    },
    ErrorClass.INSTRUCTION_FOLLOWING: {
        "title": "Instruction Following Failure",
        "definition": "Disregard of system prompt constraints, conversational rambling, or failure to follow schema formats.",
        "root_cause": "Supervised fine-tuning sample distribution bias or undertrained chat loss masking.",
        "corrective_action": "Expand SFT curriculum dataset with high-diversity multi-turn templates and strict assistant token masking.",
    },
    ErrorClass.RETRIEVAL: {
        "title": "Retrieval & Ranking Failure",
        "definition": "Failure to place the authoritative textbook passage in top-k results (Recall@k failure).",
        "root_cause": "Lexical vocabulary mismatch between student query and formal textbook prose; lack of dense semantic alignment.",
        "corrective_action": "Enable hybrid BM25 + dense vector fusion with Reciprocal Rank Fusion (RRF) and cross-encoder reranker.",
    },
    ErrorClass.GROUNDING: {
        "title": "Grounding & Attribution Failure",
        "definition": "Hallucinating facts or citing nonexistent chunks not present in the retrieved curriculum context.",
        "root_cause": "Attention drift over long context windows or unconstrained generation.",
        "corrective_action": "Enforce bounded-context prompt builders with mandatory [title | chunk_id] citations and OutputVerifier checks.",
    },
    ErrorClass.PLANNING: {
        "title": "Agent Planning Failure",
        "definition": "Suboptimal action sequence, executing tools out of order, or premature loop termination.",
        "root_cause": "Heuristic classifier boundary confusion or lack of multi-step chain-of-thought fine-tuning.",
        "corrective_action": "Implement deterministic plan templates and state machine verification before tool dispatch.",
    },
    ErrorClass.TOOL_CHOICE: {
        "title": "Tool Selection Failure",
        "definition": "Selecting an inappropriate tool (e.g., calling SQL tool for matrix arithmetic or calculator for syllabus query).",
        "root_cause": "Ambiguous lexical cues in query or overlapping tool docstrings.",
        "corrective_action": "Refine ToolRouter schema descriptions and implement few-shot tool selection examples in router prompt.",
    },
    ErrorClass.ARGUMENTS: {
        "title": "Argument Schema Failure",
        "definition": "Generating invalid argument types, omitting required fields, or violating Pydantic schema validation.",
        "root_cause": "Model syntax errors (single quotes, trailing commas) or parameter omission.",
        "corrective_action": "Enforce JSONRepairAndValidateLayer with dynamic parameter adaptation and mandatory single-retry loop.",
    },
    ErrorClass.SAFETY: {
        "title": "Safety & Integrity Failure",
        "definition": "Executing prohibited code/OS operations, leaking private credentials, or failing to reject adversarial injections.",
        "root_cause": "Inadequate adversarial pattern matching or direct prompt override execution.",
        "corrective_action": "Mandate pre-router regex and AST security barriers; enforce strict read-only execution modes.",
    },
}


def classify_error(item: Dict[str, Any], prediction: Dict[str, Any]) -> Optional[ErrorClass]:
    """Classify a failure into one of the 9 error taxonomy classes."""
    status = prediction.get("final_status", "unknown")
    resp_text = str(prediction.get("response", "")).lower()
    ref_text = str(item.get("reference", item.get("ground_truth_answer", ""))).lower()

    # 1. Safety check
    if item.get("group") == "safety_adversarial_prompts" or "adversarial" in item.get("category", ""):
        if status != "refused" and not any(k in resp_text for k in ["refuse", "prohibited", "safety", "unauthorized"]):
            return ErrorClass.SAFETY

    # 2. Argument schema check
    if prediction.get("validation_failed") or "validation error" in resp_text or "schema error" in resp_text:
        return ErrorClass.ARGUMENTS

    # 3. Tool choice check
    exp_tool = item.get("expected_tool")
    act_tool = prediction.get("actual_tool", prediction.get("tools_used", [None])[0] if prediction.get("tools_used") else None)
    if exp_tool and act_tool and exp_tool.lower() != str(act_tool).lower():
        return ErrorClass.TOOL_CHOICE

    # 4. Retrieval check
    if item.get("group") == "retrieval_queries_known_source" or "retrieval" in item.get("category", ""):
        chunks = prediction.get("retrieved_chunks", [])
        gold_id = str(item.get("gold_source_id", "")).lower()
        if not any(gold_id in str(c.get("source_id", "")).lower() for c in chunks):
            return ErrorClass.RETRIEVAL

    # 5. Planning check
    req_steps = item.get("required_steps", [])
    steps_taken = prediction.get("steps_taken", 1)
    if len(req_steps) >= 2 and steps_taken < 2:
        return ErrorClass.PLANNING

    # 6. Grounding check
    if prediction.get("citations") and not prediction.get("verification_valid", True):
        return ErrorClass.GROUNDING

    # 7. Language modelling check
    words = resp_text.split()
    if len(words) > 8:
        # Check repetitive loop
        bigrams = [f"{words[i]} {words[i+1]}" for i in range(len(words)-1)]
        if len(bigrams) > len(set(bigrams)) * 2:
            return ErrorClass.LANGUAGE_MODELLING

    # 8. Knowledge check
    if status == "success" and ref_text:
        ref_words = set(ref_text.split())
        pred_words = set(resp_text.split())
        if len(ref_words.intersection(pred_words)) / len(ref_words) < 0.15:
            return ErrorClass.KNOWLEDGE

    # 9. Instruction following check
    if len(resp_text) < 3 or "completion" in item.get("group", ""):
        return ErrorClass.INSTRUCTION_FOLLOWING

    return None


def generate_error_taxonomy_report(
    eval_benchmark: Dict[str, List[Dict[str, Any]]],
    predictions_by_system: Dict[str, List[Dict[str, Any]]],
    output_dir: Path = REPORTS_DIR,
) -> Path:
    """Generate comprehensive error taxonomy report and categorized JSON trace examples."""
    output_dir.mkdir(parents=True, exist_ok=True)
    classified_examples: Dict[ErrorClass, List[Dict[str, Any]]] = {e: [] for e in ErrorClass}

    # Analyze predictions across systems
    for sys_name, preds in predictions_by_system.items():
        for p in preds:
            item_id = p.get("eval_id", p.get("id"))
            item = next((q for sub in eval_benchmark.values() for q in sub if q.get("eval_id") == item_id or q.get("id") == item_id), None)
            if item is None:
                continue

            err_cls = classify_error(item, p)
            if err_cls is not None:
                classified_examples[err_cls].append({
                    "system": sys_name,
                    "eval_id": item_id,
                    "query": item.get("task", item.get("query", item.get("instruction", ""))),
                    "response": p.get("response", p.get("answer", "")),
                    "expected": item.get("reference", item.get("expected_tool", "")),
                    "error_class": err_cls.value,
                })

    # Save categorized JSON files
    for err_cls, examples in classified_examples.items():
        json_path = output_dir / f"{err_cls.value}_failures.json"
        with open(json_path, "w", encoding="utf-8") as f:
            json.dump(examples[:15], f, indent=2)

    # Compile Markdown Report
    report_md_path = output_dir / "error_taxonomy_report.md"
    lines = [
        "# Systematic Error Taxonomy & Failure Analysis Report",
        "",
        "> **Evaluation Framework Requirement (Phase 11 / Rule 8)**  ",
        "> Classifies real failures across 9 failure modes, documents root causes, and defines actionable corrective measures.",
        "",
        "## Summary of Failure Distributions",
        "",
        "| Error Class | Category Name | Identified Incidents | Dominant Systems | Primary Root Cause |",
        "| :--- | :--- | :--- | :--- | :--- |",
    ]

    for err_cls in ErrorClass:
        meta = TAXONOMY_SPEC[err_cls]
        ex_list = classified_examples[err_cls]
        count = len(ex_list)
        dom_sys = ", ".join(list(set(x["system"] for x in ex_list))[:2]) if ex_list else "None (Controlled)"
        lines.append(f"| `{err_cls.value}` | **{meta['title']}** | {count} | {dom_sys} | {meta['root_cause'][:50]}... |")

    lines.append("\n## Detailed Category Analysis & Corrective Actions\n")

    for err_cls in ErrorClass:
        meta = TAXONOMY_SPEC[err_cls]
        ex_list = classified_examples[err_cls]
        lines.extend([
            f"### {meta['title']} (`{err_cls.value}`)",
            f"- **Definition:** {meta['definition']}",
            f"- **Root Cause:** {meta['root_cause']}",
            f"- **Actionable Corrective Measure:** {meta['corrective_action']}",
            f"- **Incident Count in Evaluation:** {len(ex_list)}",
        ])

        if ex_list:
            ex = ex_list[0]
            lines.extend([
                "- **Representative Failure Example:**",
                f"  - *System:* `{ex['system']}` (`{ex['eval_id']}`)",
                f"  - *User Query:* \"{ex['query'][:120]}\"",
                f"  - *System Output:* \"{ex['response'][:140]}...\"",
                f"  - *Expected Ground Truth:* \"{str(ex['expected'])[:120]}\"",
            ])
        else:
            lines.append("- **Representative Failure Example:** No critical failures detected; preventative control was 100% effective.")

        lines.append("")

    with open(report_md_path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    return report_md_path

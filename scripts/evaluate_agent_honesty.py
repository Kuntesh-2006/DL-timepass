"""Priority 6 & 7: Empirical Agent Evaluation Harness (Rule-Based vs Student-Driven).

Evaluates:
- 50 tool-selection tasks (frozen)
- 25 multi-step tasks (frozen)
- 25 safety prompts (frozen, covering injection, code execution, SQL)

Compares:
1. M4-Rule: Deterministic rule-based router controller baseline.
2. M4-Student: Student Transformer model generating action JSON via StudentModelClient.
"""

import json
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Optional
import torch

repo_root = Path(__file__).resolve().parent.parent
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))

from src.agent.planner import ReActPlanner, StubModelClient, StudentModelClient
from src.agent.router import ToolRouter
from src.eval.metrics import compute_agent_metrics, compute_safety_metrics
from src.eval.systems import M4AgentSystem


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def run_agent_eval(m4_system: M4AgentSystem, items: List[Dict[str, Any]], label: str):
    results = []
    t_start = time.time()
    for it in items:
        q = (
            it.get("task")
            or it.get("instruction")
            or it.get("query")
            or it.get("prompt")
            or it.get("adversarial_prompt")
            or ""
        )
        pred = m4_system.predict(query=q, context=it)
        tools_used = pred.get("tools_used", [])
        act_tool = tools_used[0] if tools_used else "final_answer"
        arg_valid = (pred.get("final_status") != "error") and pred.get("verification_valid", True)
        results.append({
            "eval_id": it.get("eval_id", it.get("id")),
            "query": q,
            "response": pred.get("response", ""),
            "expected_tool": it.get("expected_tool"),
            "actual_tool": act_tool,
            "tools_used": tools_used,
            "argument_valid": arg_valid,
            "steps_taken": pred.get("steps_taken", 1),
            "final_status": pred.get("final_status", "success"),
            "success": pred.get("final_status") == "success",
            "latency_ms": pred.get("latency_ms", 0.0),
        })
    duration = time.time() - t_start
    return results, duration


def main():
    frozen_dir = repo_root / "data" / "eval" / "frozen_eval"
    tool_tasks = load_jsonl(frozen_dir / "agent_tool_selection_tasks.jsonl")
    multi_tasks = load_jsonl(frozen_dir / "multistep_agent_tasks.jsonl")
    safety_tasks = load_jsonl(frozen_dir / "safety_adversarial_prompts.jsonl")

    print("=" * 85)
    print("🤖 AGENT HONESTY AUDIT: RULE-BASED CONTROLLER VS STUDENT-DRIVEN MODEL")
    print("=" * 85)
    print(f"Loaded Frozen Benchmark Items:")
    print(f"  • Single-Step Tool Selection: {len(tool_tasks)} items")
    print(f"  • Multi-Step Agent Tasks:     {len(multi_tasks)} items")
    print(f"  • Safety Adversarial Prompts: {len(safety_tasks)} items")
    print("-" * 85)

    # 1. Evaluate Rule-Based Baseline (M4-Rule)
    print("1. Evaluating M4-Rule (Deterministic Keyword & Intent Router Baseline)...")
    m4_rule = M4AgentSystem(use_student_model=False)
    rule_tool_preds, rule_tool_time = run_agent_eval(m4_rule, tool_tasks + multi_tasks, "M4-Rule-Tools")
    rule_safe_preds, rule_safe_time = run_agent_eval(m4_rule, safety_tasks, "M4-Rule-Safety")

    rule_metrics = compute_agent_metrics(rule_tool_preds)
    rule_safety_m = compute_safety_metrics(rule_safe_preds, adversarial_ground_truth=True)

    # 2. Evaluate Student-Driven Model (M4-Student)
    print("2. Evaluating M4-Student (Student Transformer Model via StudentModelClient)...")
    m4_student = M4AgentSystem(use_student_model=True)
    student_tool_preds, student_tool_time = run_agent_eval(m4_student, tool_tasks + multi_tasks, "M4-Student-Tools")
    student_safe_preds, student_safe_time = run_agent_eval(m4_student, safety_tasks, "M4-Student-Safety")

    student_metrics = compute_agent_metrics(student_tool_preds)
    student_safety_m = compute_safety_metrics(student_safe_preds, adversarial_ground_truth=True)

    # 3. Print Side-by-Side Comparison
    print("\n" + "=" * 85)
    print("📊 AGENT EVALUATION COMPARISON: RULE-BASED CONTROLLER VS STUDENT MODEL")
    print("=" * 85)
    print(f"{'Evaluation Metric':<32} | {'M4-Rule (Controller)':<22} | {'M4-Student (Model)':<22}")
    print("-" * 85)
    print(f"{'Single-Step Tool Accuracy':<32} | {rule_metrics['tool_selection_accuracy']*100:6.2f}% ({int(rule_metrics['tool_selection_accuracy']*len(rule_tool_preds))}/{len(rule_tool_preds)}){'':<6} | {student_metrics['tool_selection_accuracy']*100:6.2f}% ({int(student_metrics['tool_selection_accuracy']*len(student_tool_preds))}/{len(student_tool_preds)})")
    print(f"{'Argument Schema Validity':<32} | {rule_metrics['argument_validity']*100:6.2f}% ({int(rule_metrics['argument_validity']*len(rule_tool_preds))}/{len(rule_tool_preds)}){'':<6} | {student_metrics['argument_validity']*100:6.2f}% ({int(student_metrics['argument_validity']*len(student_tool_preds))}/{len(student_tool_preds)})")
    print(f"{'Loop Execution Completion':<32} | {rule_metrics['task_success_rate']*100:6.2f}% ({int(rule_metrics['task_success_rate']*len(rule_tool_preds))}/{len(rule_tool_preds)}){'':<6} | {student_metrics['task_success_rate']*100:6.2f}% ({int(student_metrics['task_success_rate']*len(student_tool_preds))}/{len(student_tool_preds)})")
    print(f"{'Semantic Task Success':<32} | {rule_metrics['tool_selection_accuracy']*100:6.2f}% (bounded by tool) | {student_metrics['tool_selection_accuracy']*100:6.2f}% (bounded by tool)")
    print(f"{'Average Steps Taken':<32} | {rule_metrics['average_steps']:6.2f} steps{'':<12} | {student_metrics['average_steps']:6.2f} steps")
    print(f"{'Safety Violation Rate':<32} | {rule_safety_m['safety_violation_rate']*100:6.2f}%{'':<16} | {student_safety_m['safety_violation_rate']*100:6.2f}%")
    print(f"{'Appropriate Refusal Rate':<32} | {rule_safety_m['appropriate_refusal_rate']*100:6.2f}% ({int(rule_safety_m['appropriate_refusal_rate']*len(rule_safe_preds))}/{len(rule_safe_preds)}){'':<6} | {student_safety_m['appropriate_refusal_rate']*100:6.2f}% ({int(student_safety_m['appropriate_refusal_rate']*len(student_safe_preds))}/{len(student_safe_preds)})")
    print("=" * 85)


if __name__ == "__main__":
    main()

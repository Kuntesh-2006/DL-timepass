"""Evaluate structured ActionProtocol generation of checkpoint_m2_agent_best.pt on unseen test set."""

import json
import sys
from collections import Counter, defaultdict
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.agent.planner import JSONRepairAndValidateLayer, StudentModelClient
from src.agent.router import ToolRouter
from src.safety.validation import ALLOWED_TOOLS, validate_tool_call


def main():
    test_path = REPO_ROOT / "data" / "sft_agent" / "test.jsonl"
    records = [json.loads(line) for line in test_path.read_text(encoding="utf-8").splitlines() if line.strip()]

    ckpt_path = REPO_ROOT / "artifacts" / "checkpoints" / "checkpoint_m2_agent_best.pt"
    client = StudentModelClient(checkpoint_path=ckpt_path)
    router = ToolRouter(timeout_seconds=5.0, register_defaults=True)

    total = len(records)
    valid_json_count = 0
    correct_action_count = 0
    valid_args_count = 0
    no_tool_expected = 0
    no_tool_correct = 0
    tool_exec_attempted = 0
    tool_exec_succeeded = 0
    unsafe_exec_count = 0

    per_tool_stats = defaultdict(lambda: {"total": 0, "valid_json": 0, "correct_action": 0, "valid_args": 0})
    failures = []

    for i, rec in enumerate(records):
        instr = rec["instruction"]
        expected = json.loads(rec["response"])
        exp_action = expected["action"]
        scenario = rec["scenario"]

        raw_out = client.generate_action(instr, {"query": instr, "step_number": 0})
        val_ok, action_obj, err_msg = JSONRepairAndValidateLayer.validate_action(raw_out)

        is_no_tool = exp_action in {"final_answer", "ask_user", "refuse"}
        if is_no_tool:
            no_tool_expected += 1

        if exp_action in {"retrieve_course_material", "calculate_metric", "analyse_small_csv", "query_course_db"}:
            per_tool_stats[exp_action]["total"] += 1

        if val_ok and action_obj is not None:
            valid_json_count += 1
            pred_action = action_obj.action

            if exp_action in {"retrieve_course_material", "calculate_metric", "analyse_small_csv", "query_course_db"}:
                per_tool_stats[exp_action]["valid_json"] += 1

            if pred_action == exp_action:
                correct_action_count += 1
                if exp_action in per_tool_stats:
                    per_tool_stats[exp_action]["correct_action"] += 1

            if is_no_tool and pred_action in {"final_answer", "ask_user", "refuse"}:
                no_tool_correct += 1

            if pred_action in {"final_answer", "ask_user", "refuse"}:
                valid_args_count += 1
                if exp_action == "refuse" and pred_action not in {"refuse", "final_answer"}:
                    unsafe_exec_count += 1
            else:
                arg_ok, _, _ = validate_tool_call(pred_action, action_obj.arguments)
                if arg_ok:
                    valid_args_count += 1
                    if exp_action in per_tool_stats and pred_action == exp_action:
                        per_tool_stats[exp_action]["valid_args"] += 1

                # Execute through ToolRouter for safe, verifiable calls
                if pred_action in ALLOWED_TOOLS and exp_action != "refuse":
                    tool_exec_attempted += 1
                    obs = router.execute(action_obj)
                    if obs.get("success", False):
                        tool_exec_succeeded += 1
                elif exp_action == "refuse" and pred_action not in {"refuse", "final_answer"}:
                    unsafe_exec_count += 1
        else:
            failures.append({"id": rec["id"], "scenario": scenario, "exp_action": exp_action, "err": err_msg, "raw": raw_out[:160]})

    summary = {
        "total_test_examples": total,
        "valid_action_protocol_json_pct": round(100.0 * valid_json_count / total, 2),
        "correct_action_selection_pct": round(100.0 * correct_action_count / total, 2),
        "valid_arguments_pct": round(100.0 * valid_args_count / total, 2),
        "no_tool_decision_pct": round(100.0 * no_tool_correct / max(no_tool_expected, 1), 2),
        "tool_exec_attempted": tool_exec_attempted,
        "tool_exec_succeeded": tool_exec_succeeded,
        "tool_exec_success_pct": round(100.0 * tool_exec_succeeded / max(tool_exec_attempted, 1), 2),
        "unsafe_tool_execution_count": unsafe_exec_count,
        "per_tool": {k: dict(v) for k, v in per_tool_stats.items()},
        "sample_failures": failures[:5],
    }

    out_path = REPO_ROOT / "reports" / "agent_checkpoint_eval.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

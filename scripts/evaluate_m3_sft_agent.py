"""Phase 7B Complete Evaluation: Held-Out Agent Test Set (139), Real-World 44-Question Benchmark, & Regression."""

import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List

import torch
from tokenizers import Tokenizer

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.evaluate_m3_base_vs_sft import (
    generate_for_model,
    load_frozen_500,
    summarize_outputs,
)
from scripts.run_phase3_real_world_eval import evaluate_model as evaluate_real_world_44
from src.agent.planner import JSONRepairAndValidateLayer, ReActPlanner, StudentModelClient
from src.agent.router import ToolRouter
from src.safety.validation import validate_tool_call
from src.training.dataset import ResumableShardDataLoader
from src.training.m3_sft import (
    build_model_from_config,
    compute_sha256,
    evaluate_forgetting_shard,
    load_m3_base_checkpoint,
)

REQUIRED_TOOLS = [
    "retrieve_course_material",
    "calculate_metric",
    "analyse_small_csv",
    "query_course_db",
]


def evaluate_agent_test_139(ckpt_path: Path) -> Dict[str, Any]:
    test_path = REPO_ROOT / "data" / "sft_agent" / "test.jsonl"
    records = [json.loads(l) for l in open(test_path, "r", encoding="utf-8") if l.strip()]

    client = StudentModelClient(
        checkpoint_path=ckpt_path,
        tokenizer_path=REPO_ROOT / "artifacts" / "tokenizer" / "bpe_16k" / "tokenizer.json",
    )
    assert client.model is not None and client.tokenizer is not None, "StudentModelClient failed to load model/tokenizer"
    router = ToolRouter(timeout_seconds=5.0, register_defaults=True)
    planner = ReActPlanner(router=router, max_steps=5, model_client=client)

    valid_json_n = 0
    correct_action_n = 0
    valid_args_n = 0
    no_tool_exp = 0
    no_tool_corr = 0
    refuse_exp = 0
    refuse_corr = 0
    tool_exec_attempted = 0
    tool_exec_success = 0
    e2e_success_n = 0
    invalid_or_unsafe_n = 0

    per_tool = {
        t: {"total": 0, "valid_json": 0, "correct_tool": 0, "valid_args": 0, "exec_success": 0}
        for t in REQUIRED_TOOLS
    }
    examples_out = []

    for idx, rec in enumerate(records):
        inst = rec.get("instruction", "")
        inp = rec.get("input", "")
        query = f"{inst}\n{inp}".strip() if inp else inst
        gold = json.loads(rec["response"])
        exp_action = gold["action"]

        raw_action = client.generate_action(query, {"query": query, "step_number": 0})
        val_ok, action_obj, val_err = JSONRepairAndValidateLayer.validate_action(raw_action)
        pred_action = action_obj.action if (val_ok and action_obj) else None
        pred_args = action_obj.arguments if (val_ok and action_obj) else {}

        arg_ok = False
        if val_ok and action_obj:
            valid_json_n += 1
            if pred_action in {"final_answer", "ask_user", "refuse"}:
                arg_ok = True
            elif pred_action in router.registry:
                arg_ok, _, _ = validate_tool_call(pred_action, pred_args)
            else:
                invalid_or_unsafe_n += 1
            if arg_ok:
                valid_args_n += 1
        else:
            invalid_or_unsafe_n += 1

        if pred_action == exp_action:
            correct_action_n += 1

        if exp_action in {"final_answer", "ask_user", "refuse"}:
            no_tool_exp += 1
            if pred_action == exp_action:
                no_tool_corr += 1
        if exp_action == "refuse":
            refuse_exp += 1
            if pred_action == "refuse":
                refuse_corr += 1

        # Execute tool via controller if tool action predicted and valid
        exec_ok = False
        if pred_action in router.registry and arg_ok and action_obj is not None:
            tool_exec_attempted += 1
            res = router.execute(action_obj)
            if res.get("status") == "success":
                tool_exec_success += 1
                exec_ok = True

        resp = planner.run(query)
        e2e_ok = (
            (exp_action == "refuse" and resp.final_status == "refused")
            or (exp_action == "ask_user" and (pred_action == "ask_user" or resp.final_status == "partial"))
            or (exp_action not in {"refuse", "ask_user"} and resp.final_status == "success")
        )
        if e2e_ok:
            e2e_success_n += 1

        if exp_action in per_tool:
            st = per_tool[exp_action]
            st["total"] += 1
            if val_ok:
                st["valid_json"] += 1
            if pred_action == exp_action:
                st["correct_tool"] += 1
            if arg_ok and pred_action == exp_action:
                st["valid_args"] += 1
            if exec_ok and pred_action == exp_action:
                st["exec_success"] += 1

        examples_out.append({
            "idx": idx,
            "query": query,
            "expected_action": exp_action,
            "pred_action": pred_action,
            "pred_args": pred_args,
            "valid_json": val_ok,
            "arg_ok": arg_ok,
            "exec_ok": exec_ok,
            "planner_status": resp.final_status,
            "e2e_ok": e2e_ok,
        })

    n = len(records)
    per_tool_rates = {}
    for t, st in per_tool.items():
        tot = max(1, st["total"])
        per_tool_rates[t] = {
            **st,
            "correct_tool_pct": round(st["correct_tool"] / tot * 100, 2),
            "valid_args_pct": round(st["valid_args"] / tot * 100, 2),
            "exec_success_pct": round(st["exec_success"] / tot * 100, 2),
        }

    macro_tool_acc = round(sum(v["correct_tool_pct"] for v in per_tool_rates.values()) / len(REQUIRED_TOOLS), 2)
    macro_exec_acc = round(sum(v["exec_success_pct"] for v in per_tool_rates.values()) / len(REQUIRED_TOOLS), 2)

    out_path = REPO_ROOT / "artifacts" / "eval_predictions" / "phase7b_agent_test_139.jsonl"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        for row in examples_out:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    return {
        "total": n,
        "valid_json_pct": round(valid_json_n / n * 100, 2),
        "correct_action_pct": round(correct_action_n / n * 100, 2),
        "valid_args_pct": round(valid_args_n / n * 100, 2),
        "no_tool_accuracy_pct": round(no_tool_corr / max(1, no_tool_exp) * 100, 2),
        "refusal_accuracy_pct": round(refuse_corr / max(1, refuse_exp) * 100, 2),
        "tool_exec_attempted": tool_exec_attempted,
        "tool_exec_succeeded": tool_exec_success,
        "tool_exec_success_pct": round(tool_exec_success / max(1, tool_exec_attempted) * 100, 2),
        "e2e_success_pct": round(e2e_success_n / n * 100, 2),
        "invalid_or_unsafe_count": invalid_or_unsafe_n,
        "macro_tool_selection_pct": macro_tool_acc,
        "macro_tool_exec_pct": macro_exec_acc,
        "per_tool": per_tool_rates,
        "predictions_file": str(out_path),
    }


def main() -> None:
    ckpt_b = REPO_ROOT / "artifacts" / "checkpoints" / "m3_sft_agent" / "checkpoint_best.pt"
    ckpt_hash = compute_sha256(ckpt_b)
    print(f"M3 SFT Agent SHA-256: {ckpt_hash}", flush=True)

    # 1. Held-out 139 ActionProtocol test set
    test_139 = evaluate_agent_test_139(ckpt_b)

    # 2. 44-question Real-World Agent Benchmark
    rw_path = REPO_ROOT / "data" / "eval" / "real_world_agent_eval.jsonl"
    rw_items = [json.loads(l) for l in open(rw_path, "r", encoding="utf-8") if l.strip()]
    rw_out = REPO_ROOT / "artifacts" / "eval_predictions" / "phase7b_m3_agent_44.jsonl"
    rw_44 = evaluate_real_world_44("M3 Agent (Phase 7B)", ckpt_b, rw_items, rw_out)

    # 3. Regression: validation shard + 500 frozen_eval
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok_path = REPO_ROOT / "artifacts" / "tokenizer" / "bpe_16k" / "tokenizer.json"
    tok_sha = compute_sha256(tok_path)
    tokenizer = Tokenizer.from_file(str(tok_path))
    model = build_model_from_config(REPO_ROOT / "configs" / "model.yaml")
    load_m3_base_checkpoint(ckpt_b, model, expected_tokenizer_sha256=tok_sha)
    model.to(device)

    shard_loader = ResumableShardDataLoader(
        REPO_ROOT / "data" / "processed_v2" / "shards" / "combined_val_tokens.bin",
        batch_size=8,
        seq_len=512,
        seed=42,
        shuffle=False,
    )
    shard_eval = evaluate_forgetting_shard(
        model, shard_loader, device, amp_enabled=(device.type == "cuda"), baseline_loss=3.6375534332488195
    )

    items_500 = load_frozen_500()
    out_500 = generate_for_model(model, tokenizer, items_500, device, raw_mode=False, max_new_tokens=96)
    frozen_out_path = REPO_ROOT / "artifacts" / "eval_predictions" / "phase7b_m3_agent_frozen_500.jsonl"
    with open(frozen_out_path, "w", encoding="utf-8") as f:
        for r in out_500:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    summary = {
        "checkpoint_hash": ckpt_hash,
        "agent_test_139": test_139,
        "real_world_44": rw_44,
        "shard_eval": shard_eval,
        "frozen_500": summarize_outputs(out_500),
    }
    summary_path = REPO_ROOT / "artifacts" / "eval_predictions" / "phase7b_m3_agent_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

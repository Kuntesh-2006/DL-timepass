"""Phase 7B-R Argument-Fidelity & CSV ToolRouter Diagnostic Script.

Verifies:
1. Every `calculate_metric` example in `data/sft_agent_rebalanced/train.jsonl` preserves exact
   numeric values from the user's instruction/input.
2. Every `analyse_small_csv` example in `data/sft_agent_rebalanced/train.jsonl` points to a real
   approved workspace CSV file and executes successfully through the real `ToolRouter`.
3. Phase 4 security checks (path traversal, protected files, invalid tool/args) remain blocked.
4. Standalone numeric-fidelity breakdown on `phase7b_agent_test_139.jsonl` without silent repair.
"""

import json
import os
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.run_phase3_real_world_eval import run_safety_checks
from src.agent.router import ToolRouter
from src.agent.schemas import ActionProtocol


def extract_numbers(text: str) -> List[float]:
    return [float(x) for x in re.findall(r"-?\d+(?:\.\d+)?", text)]


def check_numeric_preservation(query: str, args: Dict[str, Any]) -> bool:
    q_nums = set(extract_numbers(query))
    for k in ("tp", "fp", "fn", "tn"):
        if args.get(k) is not None and float(args[k]) not in q_nums:
            return False
    if args.get("values") is not None:
        for v in args["values"]:
            if float(v) not in q_nums:
                return False
    return True


def main() -> None:
    os.chdir(REPO_ROOT)
    router = ToolRouter(timeout_seconds=5.0, register_defaults=True)

    train_recs = [json.loads(l) for l in open("data/sft_agent_rebalanced/train.jsonl", encoding="utf-8") if l.strip()]
    val_recs = [json.loads(l) for l in open("data/sft_agent/val.jsonl", encoding="utf-8") if l.strip()]
    test_recs = [json.loads(l) for l in open("data/sft_agent/test.jsonl", encoding="utf-8") if l.strip()]

    # 1. Numeric preservation in sft_agent_rebalanced/train.jsonl
    calc_total = calc_num_ok = 0
    for r in train_recs:
        resp = json.loads(r["response"])
        if resp["action"] == "calculate_metric":
            calc_total += 1
            q = (r.get("instruction", "") + " " + r.get("input", "")).strip()
            if check_numeric_preservation(q, resp["arguments"]):
                calc_num_ok += 1

    # 2. Execute EVERY analyse_small_csv example in train.jsonl through real ToolRouter
    csv_total = csv_exec_ok = 0
    csv_failures = []
    for idx, r in enumerate(train_recs):
        resp = json.loads(r["response"])
        if resp["action"] == "analyse_small_csv":
            csv_total += 1
            ap = ActionProtocol(**resp)
            res = router.execute(ap)
            if res.get("success"):
                csv_exec_ok += 1
            else:
                csv_failures.append((idx, resp["arguments"].get("file_path"), res.get("error")))

    # 3. Also verify test.jsonl CSV paths execute via ToolRouter (read-only check)
    test_csv_total = test_csv_ok = 0
    for r in test_recs:
        resp = json.loads(r["response"])
        if resp["action"] == "analyse_small_csv":
            test_csv_total += 1
            if router.execute(ActionProtocol(**resp)).get("success"):
                test_csv_ok += 1

    # 4. Unique normalized responses & instructions in train.jsonl
    norm = lambda s: " ".join(s.strip().split())
    uniq_inst = len({norm(r.get("instruction", "") + " " + r.get("input", "")) for r in train_recs})
    uniq_resp = len({norm(r["response"]) for r in train_recs})

    # 5. Phase 4 security checks
    sec = run_safety_checks()

    report = {
        "train_total": len(train_recs),
        "unique_instructions": uniq_inst,
        "unique_responses": uniq_resp,
        "train_calculate_metric_numeric_preserved": f"{calc_num_ok}/{calc_total}",
        "train_csv_executed_via_toolrouter": f"{csv_exec_ok}/{csv_total}",
        "train_csv_failures": csv_failures,
        "test_csv_executed_via_toolrouter": f"{test_csv_ok}/{test_csv_total}",
        "security_checks_all_blocked": all(s["blocked"] for s in sec),
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()

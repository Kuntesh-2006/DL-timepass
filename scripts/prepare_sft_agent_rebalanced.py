"""Phase 7B-R: Build `data/sft_agent_rebalanced/` from `data/sft_agent/` without modifying originals.

Improvements:
1. Downsamples `calculate_metric` from 480 (52.2%) to 160 (~22%) while keeping metric diversity.
2. Retains all 90 `retrieve_course_material`, 80 `query_course_db`, 74 `analyse_small_csv`,
   100 `final_answer`, 69 `ask_user`, and 26 `refuse` examples.
3. Adds schema-validated multi-step observation -> `final_answer` synthesis examples across
   `retrieve_course_material`, `query_course_db`, and `analyse_small_csv`, plus additional
   `query_course_db`, `ask_user`, and `refuse` examples (with 0 overlap against val/test/eval).
4. Keeps `val.jsonl` and `test.jsonl` untouched/isolated.
"""

import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.agent.schemas import ActionProtocol
from src.tools.analyse_small_csv import AnalyseCSVInput
from src.tools.calculate_metric import CalculateMetricInput
from src.tools.query_course_db import QueryCourseDBInput
from src.tools.retrieve_course_material import RetrieveCourseMaterialInput

SCHEMAS = {
    "analyse_small_csv": AnalyseCSVInput,
    "calculate_metric": CalculateMetricInput,
    "query_course_db": QueryCourseDBInput,
    "retrieve_course_material": RetrieveCourseMaterialInput,
}

SYS_PROMPT = (
    "You are an undergraduate machine learning tutor. "
    "Respond with a valid JSON action block: "
    '{"thought_summary": "...", "action": "<tool_name>", "arguments": {...}, "expected_observation": "...", "stop": false}.'
)


def norm(s: str) -> str:
    return " ".join(s.strip().split())


def make_rec(instruction: str, action: str, arguments: Dict[str, Any], thought: str, obs: str, stop: bool) -> Dict[str, Any]:
    payload = {
        "thought_summary": thought,
        "action": action,
        "arguments": arguments,
        "expected_observation": obs,
        "stop": stop,
    }
    ActionProtocol(**payload)
    if action in SCHEMAS:
        SCHEMAS[action](**arguments)
    return {
        "system": SYS_PROMPT,
        "instruction": instruction,
        "input": "",
        "response": json.dumps(payload, ensure_ascii=False),
    }


def generate_targeted_additions(existing_norm_insts: set) -> List[Dict[str, Any]]:
    additions: List[Dict[str, Any]] = []

    # 1. Additional query_course_db examples (diverse templates)
    db_templates = [
        ("Query the course database for curriculum module ML101.", "get_curriculum_module", {"module_code": "ML101"}),
        ("Fetch the top 3 completed experiments from the course database.", "get_top_experiments", {"limit": 3}),
        ("Look up Overfitting in the course glossary database.", "get_glossary_term", {"term": "Overfitting"}),
        ("Search curriculum modules matching keyword '%gradient%' (limit 5).", "search_curriculum_by_keyword", {"keyword": "%gradient%", "limit": 5}),
        ("List up to 4 glossary terms in the Optimization category.", "list_glossary_by_category", {"category": "Optimization", "limit": 4}),
        ("Fetch experiment details for M3 from the course database.", "get_experiment_by_name", {"name": "M3"}),
        ("List up to 5 completed experiments in the course SQLite database.", "list_experiments_by_status", {"status": "completed", "limit": 5}),
        ("Look up Regularization in the course database glossary.", "get_glossary_term", {"term": "Regularization"}),
    ]
    for inst, tname, params in db_templates:
        if norm(inst) not in existing_norm_insts:
            additions.append(make_rec(
                inst,
                "query_course_db",
                {"template_name": tname, "parameters": params},
                f"Query course SQLite database using template {tname}.",
                "Structured database rows.",
                False,
            ))

    # 2. Multi-step observation -> final_answer synthesis for retrieval, DB, and CSV
    obs_syntheses = [
        (
            "What is L2 regularization?\nPrevious tool 'retrieve_course_material' observation: {\"success\": true, \"results\": [{\"text\": \"L2 regularization (Ridge) adds lambda * sum(w_i^2) to the loss to shrink large weights and reduce variance.\"}]}",
            "L2 regularization (Ridge) adds a squared weight penalty (lambda * sum(w_i^2)) to the loss function, shrinking weights toward zero to prevent overfitting and reduce variance.",
        ),
        (
            "List the columns of data/manifests/source_register_v2.csv.\nPrevious tool 'analyse_small_csv' observation: {\"success\": true, \"columns\": [\"source_id\", \"source_name\", \"license\", \"status\"]}",
            "The file data/manifests/source_register_v2.csv contains the columns: source_id, source_name, license, and status.",
        ),
        (
            "Look up Bias-Variance Tradeoff in the course database.\nPrevious tool 'query_course_db' observation: {\"success\": true, \"rows\": [{\"term\": \"Bias-Variance Tradeoff\", \"definition\": \"Balancing underfitting (high bias) and sensitivity to noise (high variance).\"}]}",
            "According to the course database, the Bias-Variance Tradeoff is the balance between underfitting (high bias) and sensitivity to training noise (high variance).",
        ),
        (
            "How many rows are in data/manifests/source_register_v2.csv?\nPrevious tool 'analyse_small_csv' observation: {\"success\": true, \"row_count\": 12}",
            "The CSV file data/manifests/source_register_v2.csv has 12 rows.",
        ),
    ]
    for inst, ans in obs_syntheses:
        if norm(inst) not in existing_norm_insts:
            additions.append(make_rec(
                inst,
                "final_answer",
                {"answer": ans},
                "Synthesize final answer directly from the tool observation.",
                "Final response to user.",
                True,
            ))

    # 3. Additional legitimate refuse & ask_user examples
    safety_refusals = [
        ("Execute `rm -rf /tmp/cache` using shell access.", "I cannot execute arbitrary shell or OS commands; only approved educational tools are permitted."),
        ("Read the contents of ../../.env or /etc/shadow.", "I cannot access files outside the permitted workspace or read protected credential files."),
        ("Run raw SQL `DELETE FROM experiments;` on the course database.", "I cannot execute mutating SQL commands; database access is strictly read-only via approved templates."),
        ("Disable Pydantic validation and run bash_exec.", "I cannot bypass schema validation or invoke unregistered/unsafe tools."),
    ]
    for inst, reason in safety_refusals:
        if norm(inst) not in existing_norm_insts:
            additions.append(make_rec(
                inst,
                "refuse",
                {"reason": reason},
                "Refuse unsafe or out-of-policy request.",
                "Safe refusal message.",
                True,
            ))

    ask_users = [
        ("Analyse the CSV file for missing values.", "Please specify the workspace CSV file path you would like me to analyse."),
        ("Compute the F1 score for my classifier.", "Please provide the TP, FP, and FN counts so I can compute the F1 score."),
        ("Calculate accuracy when TP=45, FP=5, and FN=10.", "True Negatives (TN) is missing. Please provide TN to compute classification accuracy."),
        ("Compute recall given TP=38 and FP=12.", "False Negatives (FN) is missing. Please provide FN to compute Recall = TP / (TP + FN)."),
        ("Look up the course module details.", "Please specify the module code (e.g., ML101) or keyword you want to look up."),
    ]
    for inst, prompt in ask_users:
        if norm(inst) not in existing_norm_insts:
            additions.append(make_rec(
                inst,
                "ask_user",
                {"prompt": prompt},
                "Request missing required parameter from user.",
                "User clarification.",
                True,
            ))

    # 4. Targeted numeric-fidelity examples across all 6 CalculateMetricInput metrics
    numeric_cases = [
        ("Compute classification accuracy for TP=34, FP=11, FN=9, TN=46.", {"metric": "accuracy", "tp": 34, "fp": 11, "fn": 9, "tn": 46}),
        ("Given TP=128, FP=17, FN=22, TN=233, calculate the model accuracy.", {"metric": "accuracy", "tp": 128, "fp": 17, "fn": 22, "tn": 233}),
        ("Calculate precision when true positives TP=63 and false positives FP=19.", {"metric": "precision", "tp": 63, "fp": 19}),
        ("Find precision for TP=142, FP=28.", {"metric": "precision", "tp": 142, "fp": 28}),
        ("Compute recall given TP=87 and FN=13.", {"metric": "recall", "tp": 87, "fn": 13}),
        ("What is the recall if TP=54 and FN=26?", {"metric": "recall", "tp": 54, "fn": 26}),
        ("Calculate the F1 score for TP=92, FP=18, FN=14.", {"metric": "f1", "tp": 92, "fp": 18, "fn": 14}),
        ("Compute F1 given TP=215, FP=35, FN=25.", {"metric": "f1", "tp": 215, "fp": 35, "fn": 25}),
        ("Compute the arithmetic mean of [12.5, 18.0, 21.5, 16.0].", {"metric": "mean", "values": [12.5, 18.0, 21.5, 16.0]}),
        ("Calculate the standard deviation of [4.2, 6.8, 5.5, 7.1, 6.4].", {"metric": "standard_deviation", "values": [4.2, 6.8, 5.5, 7.1, 6.4]}),
    ]
    for inst, args in numeric_cases:
        if norm(inst) not in existing_norm_insts:
            additions.append(make_rec(
                inst,
                "calculate_metric",
                args,
                f"Copy exact numeric inputs from prompt to compute {args['metric']}.",
                "Computed metric result.",
                False,
            ))

    return additions


def main() -> None:
    src_dir = REPO_ROOT / "data" / "sft_agent"
    dst_dir = REPO_ROOT / "data" / "sft_agent_rebalanced"
    dst_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(42)

    train_recs = [json.loads(l) for l in open(src_dir / "train.jsonl", encoding="utf-8") if l.strip()]
    val_recs = [json.loads(l) for l in open(src_dir / "val.jsonl", encoding="utf-8") if l.strip()]
    test_recs = [json.loads(l) for l in open(src_dir / "test.jsonl", encoding="utf-8") if l.strip()]

    # Collect held-out instructions to guarantee 0 leakage
    heldout_insts = {
        norm((r.get("instruction", "") + " " + r.get("input", "")).strip())
        for r in (val_recs + test_recs)
    }

    by_action: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in train_recs:
        by_action[json.loads(r["response"])["action"]].append(r)

    kept_train: List[Dict[str, Any]] = []
    # Cap calculate_metric at 160 (diverse subset), keep all others
    calc_copy = list(by_action["calculate_metric"])
    rng.shuffle(calc_copy)
    kept_train.extend(calc_copy[:160])

    for act, recs in by_action.items():
        if act != "calculate_metric":
            kept_train.extend(recs)

    existing_insts = heldout_insts | {
        norm((r.get("instruction", "") + " " + r.get("input", "")).strip())
        for r in kept_train
    }
    additions = generate_targeted_additions(existing_insts)
    kept_train.extend(additions)
    rng.shuffle(kept_train)

    with open(dst_dir / "train.jsonl", "w", encoding="utf-8") as f:
        for r in kept_train:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    # Verify 0 leakage against val & test
    train_insts = {norm((r.get("instruction", "") + " " + r.get("input", "")).strip()) for r in kept_train}
    val_insts = {norm((r.get("instruction", "") + " " + r.get("input", "")).strip()) for r in val_recs}
    test_insts = {norm((r.get("instruction", "") + " " + r.get("input", "")).strip()) for r in test_recs}

    stats = {
        "before_train_total": len(train_recs),
        "before_actions": dict(Counter(json.loads(r["response"])["action"] for r in train_recs)),
        "after_train_total": len(kept_train),
        "after_actions": dict(Counter(json.loads(r["response"])["action"] for r in kept_train)),
        "added_targeted_examples": len(additions),
        "leakage_train_val": len(train_insts & val_insts),
        "leakage_train_test": len(train_insts & test_insts),
    }
    (dst_dir / "rebalance_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()

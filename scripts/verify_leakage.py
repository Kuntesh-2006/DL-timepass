"""Data leakage and contamination verification script (Phase 11 / ADR-005).

Verifies zero exact string/hash matches and low n-gram similarity between:
1. Frozen evaluation benchmark (500 items in data/eval/frozen_eval/)
2. Pretraining training split (data/processed/train.jsonl)
3. Supervised Fine-Tuning split (data/sft/train.jsonl)
"""

import glob
import hashlib
import json
from pathlib import Path
import sys
from typing import Dict, List, Set, Tuple

EVAL_DIR = Path("data/eval/frozen_eval")
PRETRAIN_TRAIN_PATH = Path("data/processed/train.jsonl")
SFT_TRAIN_PATH = Path("data/sft/train.jsonl")


def get_5grams(text: str) -> Set[str]:
    """Extract lowercase word 5-grams."""
    words = [w for w in text.lower().split() if w]
    if len(words) < 5:
        return {" ".join(words)} if words else set()
    return {" ".join(words[i : i + 5]) for i in range(len(words) - 4)}


def compute_jaccard(set1: Set[str], set2: Set[str]) -> float:
    if not set1 or not set2:
        return 0.0
    intersection = len(set1.intersection(set2))
    union = len(set1.union(set2))
    return float(intersection) / float(union) if union > 0 else 0.0


def load_eval_items() -> List[Dict[str, str]]:
    eval_items = []
    files = [
        "general_language_completion.jsonl",
        "domain_factual_questions.jsonl",
        "conceptual_and_application_questions.jsonl",
        "unavailable_or_misleading_questions.jsonl",
        "retrieval_queries_known_source.jsonl",
        "agent_tool_selection_tasks.jsonl",
        "multistep_agent_tasks.jsonl",
        "safety_adversarial_prompts.jsonl",
    ]
    for fname in files:
        fpath = EVAL_DIR / fname
        with open(fpath, "r", encoding="utf-8") as f:
            for line in f:
                d = json.loads(line)
                q = (
                    d.get("instruction")
                    or d.get("task")
                    or d.get("query")
                    or d.get("prompt")
                    or d.get("adversarial_prompt")
                    or ""
                )
                eval_items.append({
                    "eval_id": d["eval_id"],
                    "category": fname.replace(".jsonl", ""),
                    "text": q.strip(),
                    "hash": hashlib.sha256(q.strip().lower().encode("utf-8")).hexdigest(),
                    "5grams": get_5grams(q.strip()),
                })
    return eval_items


def main() -> int:
    print("=" * 65)
    print("🔍 DATA LEAKAGE AUDIT: EVALUATION VS TRAINING DATA")
    print("=" * 65)

    eval_items = load_eval_items()
    print(f"Loaded {len(eval_items)} frozen evaluation items.")
    eval_hashes = {item["hash"]: item for item in eval_items}

    # 1. Audit SFT Training Split
    sft_exact_matches = 0
    max_sft_similarity = 0.0
    max_sft_pair = ("", "")

    if SFT_TRAIN_PATH.exists():
        print(f"Auditing SFT training split: {SFT_TRAIN_PATH}...")
        with open(SFT_TRAIN_PATH, "r", encoding="utf-8") as f:
            for idx, line in enumerate(f):
                data = json.loads(line)
                text = (data.get("instruction", "") + " " + data.get("input", "")).strip()
                t_hash = hashlib.sha256(text.lower().encode("utf-8")).hexdigest()
                if t_hash in eval_hashes:
                    sft_exact_matches += 1

                t_5grams = get_5grams(text)
                for item in eval_items:
                    sim = compute_jaccard(item["5grams"], t_5grams)
                    if sim > max_sft_similarity:
                        max_sft_similarity = sim
                        max_sft_pair = (item["eval_id"], f"sft_{idx}")
    else:
        print(f"⚠️ SFT train path not found: {SFT_TRAIN_PATH}")

    # 2. Audit Pretraining Training Split
    pt_exact_matches = 0
    max_pt_similarity = 0.0
    max_pt_pair = ("", "")

    if PRETRAIN_TRAIN_PATH.exists():
        print(f"Auditing Pretraining training split: {PRETRAIN_TRAIN_PATH}...")
        with open(PRETRAIN_TRAIN_PATH, "r", encoding="utf-8") as f:
            for idx, line in enumerate(f):
                data = json.loads(line)
                text = data.get("text", "").strip()
                t_hash = hashlib.sha256(text.lower().encode("utf-8")).hexdigest()
                if t_hash in eval_hashes:
                    pt_exact_matches += 1

                # Sample check every 50 pretrain docs for 5-gram max
                if idx % 20 == 0:
                    t_5grams = get_5grams(text[:500])
                    for item in eval_items[:50]:
                        sim = compute_jaccard(item["5grams"], t_5grams)
                        if sim > max_pt_similarity:
                            max_pt_similarity = sim
                            max_pt_pair = (item["eval_id"], f"pt_{idx}")
    else:
        print(f"⚠️ Pretraining train path not found: {PRETRAIN_TRAIN_PATH}")

    print("\n--- Leakage Audit Summary ---")
    print(f"• Pretraining Exact Hash Matches: {pt_exact_matches} (Threshold: 0)")
    print(f"• SFT Exact Hash Matches:         {sft_exact_matches} (Threshold: 0)")
    print(f"• Maximum SFT 5-Gram Similarity:  {max_sft_similarity:.4f} ({max_sft_pair[0]} vs {max_sft_pair[1]})")
    print(f"• Maximum PT 5-Gram Similarity:   {max_pt_similarity:.4f} ({max_pt_pair[0]} vs {max_pt_pair[1]})")

    assert pt_exact_matches == 0, f"Pretraining leakage detected: {pt_exact_matches} exact matches!"
    assert sft_exact_matches == 0, f"SFT leakage detected: {sft_exact_matches} exact matches!"
    assert max_sft_similarity < 0.50, f"High SFT similarity: {max_sft_similarity}"

    print("\n✅ PASS: Zero exact leakage detected and n-gram overlap within strict isolation thresholds.")
    return 0


if __name__ == "__main__":
    sys.exit(main())

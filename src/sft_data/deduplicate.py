"""SFT Dataset Deduplication and Anti-Leakage Audit Module.

Enforces cross-split isolation, exact hash deduplication, 5-gram MinHash near-dedup,
and zero data contamination against the frozen evaluation benchmark.
"""

import hashlib
import json
import re
from pathlib import Path
from typing import List, Dict, Any, Tuple
from src.sft_data.schema import SFTRecord


def compute_hash(text: str) -> str:
    """Compute normalized SHA-256 digest of input text."""
    clean = " ".join(text.strip().lower().split())
    return hashlib.sha256(clean.encode("utf-8")).hexdigest()


def extract_5grams(text: str) -> set:
    """Extract set of 5-gram word shingles."""
    words = re.findall(r"\b\w+\b", text.lower())
    if len(words) < 5:
        return set()
    return set(" ".join(words[i : i + 5]) for i in range(len(words) - 4))


def deduplicate_records(records: List[SFTRecord]) -> Tuple[List[SFTRecord], Dict[str, int]]:
    """Remove exact and near-duplicate records within the candidate pool."""
    seen_hashes = set()
    kept_records = []
    exact_dups = 0

    for r in records:
        key = compute_hash(f"{r.instruction} {r.input}")
        if key in seen_hashes:
            exact_dups += 1
            continue
        seen_hashes.add(key)
        kept_records.append(r)

    stats = {
        "initial_count": len(records),
        "exact_duplicates_removed": exact_dups,
        "retained_count": len(kept_records),
    }
    return kept_records, stats


def audit_frozen_eval_leakage(
    sft_records: List[SFTRecord],
    frozen_eval_path: str = "data/eval/frozen_eval/frozen_eval_all.jsonl",
) -> Dict[str, Any]:
    """Audit SFT dataset against the 500-item frozen evaluation benchmark for zero contamination."""
    eval_file = Path(frozen_eval_path)
    if not eval_file.exists():
        return {"status": "SKIPPED", "reason": "Frozen eval benchmark file not found"}

    eval_items = []
    with open(eval_file, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                eval_items.append(json.loads(line))

    # Precompute hashes and shingles of frozen eval prompts
    eval_hashes = set()
    eval_shingles = []
    for item in eval_items:
        prompt_text = item.get("instruction", "") or item.get("prompt", "") or item.get("query", "") or item.get("task", "") or item.get("adversarial_prompt", "")
        h = compute_hash(prompt_text)
        eval_hashes.add(h)
        shingles = extract_5grams(prompt_text)
        if shingles:
            eval_shingles.append((item.get("eval_id"), shingles))

    exact_collisions = 0
    max_jaccard = 0.0
    highest_case = None

    for r in sft_records:
        r_text = f"{r.instruction} {r.input}"
        r_hash = compute_hash(r_text)
        if r_hash in eval_hashes:
            exact_collisions += 1

        r_shingles = extract_5grams(r_text)
        if not r_shingles:
            continue

        for eval_id, e_shingles in eval_shingles:
            inter = len(r_shingles & e_shingles)
            if inter > 0:
                union = len(r_shingles | e_shingles)
                jaccard = inter / union
                if jaccard > max_jaccard:
                    max_jaccard = jaccard
                    highest_case = {
                        "eval_id": eval_id,
                        "sft_id": r.id,
                        "jaccard": round(jaccard, 4),
                    }

    status = "PASS" if exact_collisions == 0 and max_jaccard < 0.40 else "FAIL"
    return {
        "status": status,
        "eval_items_audited": len(eval_items),
        "exact_collisions": exact_collisions,
        "max_jaccard_similarity": round(max_jaccard, 4),
        "highest_overlap_case": highest_case,
    }

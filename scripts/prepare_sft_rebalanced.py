"""Reproducible preprocessing script to build `data/sft_rebalanced/` from `data/sft_clean/`.

Safeguards:
- Never modifies `data/sft/` or `data/sft_clean/`.
- Caps repeated refusal templates at 30 per refusal-reason prefix family (preserving diversity).
- Caps exact duplicate non-refusal responses (e.g., 6 dominant diagnostic templates) at 5 per response.
- Preserves all 890 calculation examples (different formulas/inputs/numerical reasoning) and all 1,340 grounded_qa examples.
- Preserves ALL 839 original validation records in `val.jsonl`.
- Creates a separate diagnostic subset `val_no_overlap.jsonl` with 0 normalized response overlap with `train.jsonl`.
"""

import json
import random
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List


REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "data" / "sft_clean"
DST_DIR = REPO_ROOT / "data" / "sft_rebalanced"


def norm(text: str) -> str:
    return " ".join(text.strip().split())


def load_jsonl(path: Path) -> List[Dict[str, Any]]:
    with open(path, "r", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def write_jsonl(path: Path, records: List[Dict[str, Any]]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")


def main() -> None:
    DST_DIR.mkdir(parents=True, exist_ok=True)
    rng = random.Random(42)

    orig_train = load_jsonl(SRC_DIR / "train.jsonl")
    orig_val = load_jsonl(SRC_DIR / "val.jsonl")

    # 1. Rebalance training set
    refusal_by_prefix: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    non_refusal_by_resp: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    kept_calc_and_qa: List[Dict[str, Any]] = []

    for rec in orig_train:
        cat = rec.get("category")
        if cat == "refusal_insufficiency":
            prefix = norm(rec.get("response", ""))[:45]
            refusal_by_prefix[prefix].append(rec)
        elif cat in ("calculation", "grounded_qa"):
            # Preserve all calculation (distinct formulas/numbers) and grounded_qa (100% unique)
            kept_calc_and_qa.append(rec)
        else:
            non_refusal_by_resp[norm(rec.get("response", ""))].append(rec)

    kept_train: List[Dict[str, Any]] = list(kept_calc_and_qa)

    # Cap each refusal-reason prefix family at 30
    for prefix in sorted(refusal_by_prefix.keys()):
        bucket = list(refusal_by_prefix[prefix])
        rng.shuffle(bucket)
        kept_train.extend(bucket[:30])

    # Cap exact duplicate responses in application_diagnosis, comparison, definition_explanation at 5
    for resp_key in sorted(non_refusal_by_resp.keys()):
        bucket = list(non_refusal_by_resp[resp_key])
        if len(bucket) > 5:
            rng.shuffle(bucket)
            kept_train.extend(bucket[:5])
        else:
            kept_train.extend(bucket)

    rng.shuffle(kept_train)

    # 2. Validation: preserve ALL 839 records in val.jsonl + separate diagnostic val_no_overlap.jsonl
    train_norm_resps = {norm(r.get("response", "")) for r in kept_train}
    val_no_overlap = [r for r in orig_val if norm(r.get("response", "")) not in train_norm_resps]

    write_jsonl(DST_DIR / "train.jsonl", kept_train)
    write_jsonl(DST_DIR / "val.jsonl", orig_val)
    write_jsonl(DST_DIR / "val_no_overlap.jsonl", val_no_overlap)

    stats = {
        "before_train": {
            "total": len(orig_train),
            "unique_responses": len({norm(r.get("response", "")) for r in orig_train}),
            "categories": dict(Counter(r.get("category") for r in orig_train)),
        },
        "after_train": {
            "total": len(kept_train),
            "unique_responses": len({norm(r.get("response", "")) for r in kept_train}),
            "categories": dict(Counter(r.get("category") for r in kept_train)),
        },
        "val_preserved": {
            "total": len(orig_val),
            "unique_responses": len({norm(r.get("response", "")) for r in orig_val}),
            "overlap_with_rebalanced_train_records": len(orig_val) - len(val_no_overlap),
            "categories": dict(Counter(r.get("category") for r in orig_val)),
        },
        "val_no_overlap_diagnostic": {
            "total": len(val_no_overlap),
            "unique_responses": len({norm(r.get("response", "")) for r in val_no_overlap}),
            "categories": dict(Counter(r.get("category") for r in val_no_overlap)),
        },
    }
    (DST_DIR / "rebalance_stats.json").write_text(json.dumps(stats, indent=2), encoding="utf-8")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()

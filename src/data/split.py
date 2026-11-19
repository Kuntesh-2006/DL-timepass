"""Document-level splitting before chunking and tokenizing (Rule 7).

Rule 7: Split by source document BEFORE chunking and tokenizing.
Tokenizer is trained on the train split only.
"""

from datetime import datetime, timezone
import json
import os
from pathlib import Path
import random
import stat
from typing import Any, Dict, List, Optional, Set, Tuple
from src.data.deduplicate import compute_content_sha256
from src.data.ingest import make_immutable


def document_level_split(
    documents: List[Dict[str, Any]],
    train_ratio: float = 0.85,
    val_ratio: float = 0.075,
    test_ratio: float = 0.075,
    seed: int = 42,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Split documents at the full document boundary BEFORE chunking or tokenizing.

    Ensures 100% deterministic partitioning and zero cross-split document leakage.
    """
    assert abs((train_ratio + val_ratio + test_ratio) - 1.0) < 1e-5, "Ratios must sum to 1.0"

    # Sort documents first by content hash to guarantee order invariance prior to shuffle
    sorted_docs = sorted(
        documents,
        key=lambda d: d.get("content_sha256") or compute_content_sha256(d.get("text", "")),
    )

    # Check if stream metadata exists across documents for stratified partitioning
    streams_present = {d.get("stream") for d in sorted_docs if d.get("stream")}
    if len(streams_present) > 1:
        from collections import defaultdict
        stream_groups = defaultdict(list)
        for d in sorted_docs:
            stream_groups[d.get("stream", "default")].append(d)

        train_docs = []
        val_docs = []
        test_docs = []

        stream_order = {st: idx for idx, st in enumerate(sorted(stream_groups.keys()))}
        for st in sorted(stream_groups.keys()):
            st_docs = stream_groups[st]
            rng = random.Random(seed + stream_order[st] * 1000)

            if st in ("code", "code_formula"):
                # Group code stream strictly by parent FILE: all sections of one tutorial/module go to the same split
                parent_map = defaultdict(list)
                for d in st_docs:
                    p_file = d.get("parent_file") or d.get("doc_id")
                    parent_map[p_file].append(d)

                sorted_parents = sorted(parent_map.keys())
                shuffled_parents = list(sorted_parents)
                rng.shuffle(shuffled_parents)

                num_parents = len(shuffled_parents)
                if num_parents >= 4:
                    # Aim for at least 5 parent files in validation and test
                    min_parents = 5 if num_parents >= 15 else 2
                    n_val_parents = max(int(num_parents * val_ratio), min_parents)
                    n_test_parents = max(int(num_parents * test_ratio), min_parents)
                    n_train_parents = num_parents - n_val_parents - n_test_parents

                    for p in shuffled_parents[:n_train_parents]:
                        train_docs.extend(parent_map[p])
                    for p in shuffled_parents[n_train_parents : n_train_parents + n_val_parents]:
                        val_docs.extend(parent_map[p])
                    for p in shuffled_parents[n_train_parents + n_val_parents :]:
                        test_docs.extend(parent_map[p])
                else:
                    for p in shuffled_parents:
                        train_docs.extend(parent_map[p])
            else:
                shuffled = list(st_docs)
                rng.shuffle(shuffled)

                m = len(shuffled)
                if m >= 4:
                    # Stratified split with guaranteed minimum representation in validation and test
                    n_val = max(int(m * val_ratio), 2)
                    n_test = max(int(m * test_ratio), 2)
                    n_train = m - n_val - n_test
                    train_docs.extend(shuffled[:n_train])
                    val_docs.extend(shuffled[n_train : n_train + n_val])
                    test_docs.extend(shuffled[n_train + n_val :])
                else:
                    train_docs.extend(shuffled)
    else:
        rng = random.Random(seed)
        shuffled = list(sorted_docs)
        rng.shuffle(shuffled)

        n = len(shuffled)
        train_end = int(n * train_ratio)
        val_end = train_end + int(n * val_ratio)

        train_docs = shuffled[:train_end]
        val_docs = shuffled[train_end:val_end]
        test_docs = shuffled[val_end:]

    # Verification of zero leakage
    train_ids = {d.get("id") or d.get("doc_id") for d in train_docs}
    val_ids = {d.get("id") or d.get("doc_id") for d in val_docs}
    test_ids = {d.get("id") or d.get("doc_id") for d in test_docs}

    assert train_ids.isdisjoint(val_ids), "Critical Failure: Train and Validation sets share document IDs!"
    assert train_ids.isdisjoint(test_ids), "Critical Failure: Train and Test sets share document IDs!"
    assert val_ids.isdisjoint(test_ids), "Critical Failure: Validation and Test sets share document IDs!"

    # Verification of zero parent_file leakage for code stream (Rule Item 2)
    train_code_parents = {d.get("parent_file") for d in train_docs if d.get("parent_file") and d.get("stream") in ("code", "code_formula")}
    val_code_parents = {d.get("parent_file") for d in val_docs if d.get("parent_file") and d.get("stream") in ("code", "code_formula")}
    test_code_parents = {d.get("parent_file") for d in test_docs if d.get("parent_file") and d.get("stream") in ("code", "code_formula")}

    assert train_code_parents.isdisjoint(val_code_parents), "Critical Failure: Train and Validation share code parent files!"
    assert train_code_parents.isdisjoint(test_code_parents), "Critical Failure: Train and Test share code parent files!"
    assert val_code_parents.isdisjoint(test_code_parents), "Critical Failure: Validation and Test share code parent files!"

    return train_docs, val_docs, test_docs


def write_split_manifests(
    train_docs: List[Dict[str, Any]],
    val_docs: List[Dict[str, Any]],
    test_docs: List[Dict[str, Any]],
    manifest_dir: Path = Path("data/manifests"),
    seed: int = 42,
    timestamp: Optional[str] = "2026-11-19T00:00:00Z",
) -> Dict[str, Path]:
    """Write immutable split manifests with document IDs, source licenses, and cryptographic hashes."""
    manifest_dir = Path(manifest_dir)
    manifest_dir.mkdir(parents=True, exist_ok=True)

    iso_timestamp = timestamp or "2026-11-19T00:00:00Z"
    manifest_paths = {}

    splits = [
        ("train", train_docs, manifest_dir / "train_manifest.json"),
        ("val", val_docs, manifest_dir / "val_manifest.json"),
        ("test", test_docs, manifest_dir / "test_manifest.json"),
    ]

    for split_name, docs, out_path in splits:
        # If output file exists and is read-only, remove read-only flag for rewrite
        if out_path.exists():
            try:
                os.chmod(out_path, stat.S_IWRITE | stat.S_IREAD)
            except Exception:
                pass

        total_chars = sum(len(d.get("text", "")) for d in docs)
        total_words = sum(len(d.get("text", "").split()) for d in docs)
        total_tokens = sum(d.get("approx_tokens", max(int(len(d.get("text", "")) / 4.2), 1)) for d in docs)

        doc_entries = []
        for d in docs:
            text = d.get("text", "")
            doc_id = d.get("id") or d.get("doc_id")
            doc_entries.append({
                "doc_id": doc_id,
                "source_id": d.get("source_id", "UNKNOWN"),
                "parent_file": d.get("parent_file", doc_id),
                "title": d.get("title", ""),
                "topic": d.get("topic", "general_ml_foundations"),
                "difficulty": d.get("difficulty", "introductory"),
                "quality_score": d.get("quality_score", 1.0),
                "license": d.get("license", "UNKNOWN"),
                "content_sha256": d.get("content_sha256") or compute_content_sha256(text),
                "char_count": len(text),
                "word_count": len(text.split()),
                "approx_tokens": d.get("approx_tokens", max(int(len(text) / 4.2), 1)),
            })

        payload = {
            "split": split_name,
            "generated_at": iso_timestamp,
            "split_seed": seed,
            "total_documents": len(docs),
            "total_characters": total_chars,
            "total_words": total_words,
            "total_approx_tokens": total_tokens,
            "documents": doc_entries,
        }

        with open(out_path, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)

        # Enforce immutability
        make_immutable(out_path)
        manifest_paths[split_name] = out_path

    return manifest_paths

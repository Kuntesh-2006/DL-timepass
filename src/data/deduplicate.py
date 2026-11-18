"""Document deduplication module supporting exact SHA-256 and MinHash LSH near-deduplication.

Follows ADR-006 & Rule 6:
- Exact content hashing via SHA-256.
- Near-duplicate detection via MinHash LSH (datasketch).
- Domain Stream Priority (ADR-006): When near-duplicate collisions occur between general
  background text and domain ML text, the domain document is preserved.
"""

import hashlib
import re
from typing import Any, Dict, List, Optional, Set, Tuple
from datasketch import MinHash, MinHashLSH


def compute_content_sha256(text: str) -> str:
    """Compute normalized SHA-256 content hash."""
    normalized = " ".join(text.strip().split())
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()


def exact_deduplicate(
    documents: List[Dict[str, Any]],
    prioritize_domain: bool = True,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Deduplicate documents by exact SHA-256 content hash.

    If collisions occur between general and domain streams, the domain document is retained (ADR-006).
    """
    seen_hashes: Dict[str, Dict[str, Any]] = {}
    exact_duplicates_removed = 0
    collisions: List[Dict[str, str]] = []

    for doc in documents:
        text = doc.get("text", "")
        h = compute_content_sha256(text)
        doc_source = doc.get("source_id", "")
        doc_is_domain = "SRC-DOM" in doc_source or "SRC-COD" in doc_source

        if h in seen_hashes:
            exact_duplicates_removed += 1
            existing = seen_hashes[h]
            existing_is_domain = "SRC-DOM" in existing.get("source_id", "") or "SRC-COD" in existing.get("source_id", "")

            # If existing is general and new is domain, replace with domain document
            if prioritize_domain and doc_is_domain and not existing_is_domain:
                collisions.append({
                    "retained": doc.get("id", doc.get("doc_id", "")),
                    "removed": existing.get("id", existing.get("doc_id", "")),
                    "reason": "domain_priority_over_general",
                    "hash": h,
                })
                doc_copy = dict(doc)
                doc_copy["content_sha256"] = h
                seen_hashes[h] = doc_copy
            else:
                collisions.append({
                    "retained": existing.get("id", existing.get("doc_id", "")),
                    "removed": doc.get("id", doc.get("doc_id", "")),
                    "reason": "exact_hash_match",
                    "hash": h,
                })
        else:
            doc_copy = dict(doc)
            doc_copy["content_sha256"] = h
            seen_hashes[h] = doc_copy

    unique_docs = list(seen_hashes.values())
    stats = {
        "initial_count": len(documents),
        "unique_count": len(unique_docs),
        "exact_duplicates_removed": exact_duplicates_removed,
        "exact_duplicate_rate": round(exact_duplicates_removed / len(documents), 4) if documents else 0.0,
        "collisions": collisions,
    }
    return unique_docs, stats


def create_minhash(
    text: str,
    num_perm: int = 128,
    shingle_size: int = 5,
    shingle_type: str = "word",
    seed: int = 42,
) -> MinHash:
    """Generate MinHash signature for document shingles."""
    m = MinHash(num_perm=num_perm, seed=seed)

    if shingle_type == "word":
        words = re.findall(r"\b\w+\b", text.lower())
        if len(words) < shingle_size:
            shingles = [" ".join(words)] if words else [""]
        else:
            shingles = [" ".join(words[i : i + shingle_size]) for i in range(len(words) - shingle_size + 1)]
    else:
        # Character shingles
        clean = " ".join(text.lower().split())
        if len(clean) < shingle_size:
            shingles = [clean] if clean else [""]
        else:
            shingles = [clean[i : i + shingle_size] for i in range(len(clean) - shingle_size + 1)]

    encoded_shingles = [s.encode("utf-8") for s in shingles]
    if hasattr(m, "update_batch"):
        m.update_batch(encoded_shingles)
    else:
        for s in encoded_shingles:
            m.update(s)

    return m


def minhash_deduplicate(
    documents: List[Dict[str, Any]],
    threshold: float = 0.85,
    num_perm: int = 128,
    shingle_size: int = 5,
    shingle_type: str = "word",
    prioritize_domain: bool = True,
    seed: int = 42,
) -> Tuple[List[Dict[str, Any]], Dict[str, Any]]:
    """Near-duplicate deduplication using MinHash LSH.

    Groups documents by Jaccard similarity >= threshold. In each cluster, prioritizes
    domain ML documents (ADR-006) and documents with higher quality score / word count.
    """
    if not documents:
        return [], {"initial_count": 0, "unique_count": 0, "near_duplicates_removed": 0, "clusters": []}

    lsh = MinHashLSH(threshold=threshold, num_perm=num_perm)
    minhashes: Dict[str, MinHash] = {}
    doc_map: Dict[str, Dict[str, Any]] = {}

    for idx, doc in enumerate(documents):
        doc_key = doc.get("id") or doc.get("doc_id") or f"doc_{idx}"
        m = create_minhash(
            doc.get("text", ""),
            num_perm=num_perm,
            shingle_size=shingle_size,
            shingle_type=shingle_type,
            seed=seed,
        )
        minhashes[doc_key] = m
        doc_map[doc_key] = doc
        lsh.insert(doc_key, m)

    removed_keys: Set[str] = set()
    clusters: List[Dict[str, Any]] = []

    for doc_key, doc in doc_map.items():
        if doc_key in removed_keys:
            continue

        matches = lsh.query(minhashes[doc_key])
        if len(matches) > 1:
            # Cluster found: select best document to keep
            cluster_docs = [doc_map[k] for k in matches if k not in removed_keys]
            if len(cluster_docs) <= 1:
                continue

            # Sorting key: 1. Is domain stream (1 or 0), 2. Quality score, 3. Word length
            def rank_doc(d: Dict[str, Any]) -> Tuple[int, float, int]:
                src = d.get("source_id", "")
                is_dom = 1 if (prioritize_domain and ("SRC-DOM" in src or "SRC-COD" in src)) else 0
                q_score = d.get("quality_score", 0.5)
                w_len = len(d.get("text", "").split())
                return (is_dom, q_score, w_len)

            sorted_cluster = sorted(cluster_docs, key=rank_doc, reverse=True)
            retained = sorted_cluster[0]
            retained_key = retained.get("id") or retained.get("doc_id")

            cluster_removed = []
            for discarded in sorted_cluster[1:]:
                discarded_key = discarded.get("id") or discarded.get("doc_id")
                removed_keys.add(discarded_key)
                cluster_removed.append(discarded_key)

            clusters.append({
                "retained_id": retained_key,
                "retained_source": retained.get("source_id", ""),
                "removed_ids": cluster_removed,
                "cluster_size": len(cluster_docs),
            })

    unique_docs = [doc for key, doc in doc_map.items() if key not in removed_keys]

    stats = {
        "initial_count": len(documents),
        "unique_count": len(unique_docs),
        "near_duplicates_removed": len(removed_keys),
        "near_duplicate_rate": round(len(removed_keys) / len(documents), 4) if documents else 0.0,
        "clusters_detected": len(clusters),
        "clusters": clusters,
    }
    return unique_docs, stats


def deduplicate_documents(documents: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Backward-compatible entry point for deduplication."""
    exact_unique, _ = exact_deduplicate(documents)
    near_unique, _ = minhash_deduplicate(exact_unique)
    return near_unique

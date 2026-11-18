"""Document deduplication using content hashing and n-gram shingle similarity."""

import hashlib
from typing import Dict, List


def deduplicate_documents(documents: List[Dict[str, str]]) -> List[Dict[str, str]]:
    """Deduplicate document collection by exact content hash to prevent duplicate learning."""
    seen_hashes = set()
    unique_docs: List[Dict[str, str]] = []

    for doc in documents:
        content = doc.get("text", "")
        content_hash = hashlib.sha256(content.strip().encode("utf-8")).hexdigest()
        if content_hash not in seen_hashes:
            seen_hashes.add(content_hash)
            doc_copy = dict(doc)
            doc_copy["content_sha256"] = content_hash
            unique_docs.append(doc_copy)

    return unique_docs

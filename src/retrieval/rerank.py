"""Passage reranking with heuristic lexical overlap and similarity combination."""

from typing import Any, Dict, List


def rerank_passages(
    query: str,
    passages: List[Dict[str, Any]],
    top_k: int = 3,
) -> List[Dict[str, Any]]:
    """Rerank retrieved passages combining dense score with lexical query term coverage."""
    query_terms = set(query.lower().split())

    scored = []
    for p in passages:
        text_lower = p.get("text", "").lower()
        overlap = sum(1 for term in query_terms if term in text_lower)
        lexical_boost = overlap / max(len(query_terms), 1)
        final_score = 0.7 * p.get("score", 0.5) + 0.3 * lexical_boost
        p_copy = dict(p)
        p_copy["rerank_score"] = float(final_score)
        scored.append(p_copy)

    scored.sort(key=lambda x: x["rerank_score"], reverse=True)
    return scored[:top_k]

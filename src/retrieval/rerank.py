"""Passage reranking module: Cross-Encoder and Lightweight Reranker (Phase 8).

Supports:
1. Cross-Encoder (declared cross-encoder/ms-marco-MiniLM-L-6-v2)
2. Lightweight Scoring (lexical term coverage + title match + dense score)
3. No-op (none / pass-through)
Switchable dynamically by configuration or parameter.
"""

from typing import Any, Dict, List, Optional
import numpy as np

_CACHED_CROSS_ENCODER = None


def get_cross_encoder(model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"):
    """Retrieve or cache CrossEncoder model instance."""
    global _CACHED_CROSS_ENCODER
    if _CACHED_CROSS_ENCODER is None:
        try:
            from sentence_transformers import CrossEncoder
            import torch
            device = "cuda" if torch.cuda.is_available() else "cpu"
            _CACHED_CROSS_ENCODER = CrossEncoder(model_name, device=device)
        except Exception:
            _CACHED_CROSS_ENCODER = None
    return _CACHED_CROSS_ENCODER


def rerank_lightweight(
    query: str,
    passages: List[Dict[str, Any]],
    top_k: int = 3,
) -> List[Dict[str, Any]]:
    """Rerank candidates using lightweight lexical overlap, title match, and prior score."""
    if not passages:
        return []

    q_words = set(query.lower().split())
    scored = []
    for p in passages:
        text_lower = p.get("text", "").lower()
        title_lower = p.get("title", "").lower()

        # Word overlap
        overlap = sum(1 for w in q_words if w in text_lower)
        lexical_coverage = overlap / max(len(q_words), 1)

        # Title match bonus
        title_bonus = 0.2 if any(w in title_lower for w in q_words) else 0.0

        prior_score = p.get("score", 0.5)
        # Normalize prior score roughly to [0, 1] range if needed
        norm_prior = max(0.0, min(1.0, prior_score if prior_score <= 1.0 else prior_score / 20.0))

        final_score = 0.5 * norm_prior + 0.35 * lexical_coverage + 0.15 * title_bonus

        p_copy = dict(p)
        p_copy["rerank_score"] = float(final_score)
        p_copy["reranker_type"] = "lightweight"
        scored.append(p_copy)

    scored.sort(key=lambda x: x["rerank_score"], reverse=True)
    return scored[:top_k]


def rerank_cross_encoder(
    query: str,
    passages: List[Dict[str, Any]],
    top_k: int = 3,
    model_name: str = "cross-encoder/ms-marco-MiniLM-L-6-v2",
) -> List[Dict[str, Any]]:
    """Rerank candidates using the declared deep cross-encoder model."""
    if not passages:
        return []

    encoder = get_cross_encoder(model_name)
    if encoder is None:
        # Fallback to lightweight if cross-encoder cannot be loaded
        return rerank_lightweight(query, passages, top_k=top_k)

    pairs = [(query, p.get("text", "")) for p in passages]
    try:
        raw_scores = encoder.predict(pairs, show_progress_bar=False)
        scored = []
        for p, score in zip(passages, raw_scores):
            p_copy = dict(p)
            p_copy["rerank_score"] = float(score)
            p_copy["reranker_type"] = "cross_encoder"
            scored.append(p_copy)

        scored.sort(key=lambda x: x["rerank_score"], reverse=True)
        return scored[:top_k]
    except Exception:
        return rerank_lightweight(query, passages, top_k=top_k)


def rerank_passages(
    query: str,
    passages: List[Dict[str, Any]],
    top_k: int = 3,
    reranker_type: str = "cross_encoder",
) -> List[Dict[str, Any]]:
    """Rerank passages using the specified reranker strategy ('cross_encoder', 'lightweight', or 'none')."""
    if not passages or top_k <= 0:
        return []

    if reranker_type == "none":
        # Pass-through top_k with unchanged ordering
        results = []
        for p in passages[:top_k]:
            p_copy = dict(p)
            p_copy["rerank_score"] = float(p.get("score", 0.0))
            p_copy["reranker_type"] = "none"
            results.append(p_copy)
        return results
    elif reranker_type == "lightweight":
        return rerank_lightweight(query, passages, top_k=top_k)
    else:
        # Default cross_encoder
        return rerank_cross_encoder(query, passages, top_k=top_k)

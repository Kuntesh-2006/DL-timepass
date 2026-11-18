"""Dense passage retrieval pipeline."""

from typing import Any, Dict, List
from src.retrieval.embed import embed_texts
from src.retrieval.index import VectorIndex


def retrieve_relevant_chunks(
    query: str,
    index: VectorIndex,
    top_k: int = 3,
) -> List[Dict[str, Any]]:
    """Retrieve top-k relevant document chunks for an educational query."""
    if not query.strip():
        return []
    q_emb = embed_texts([query], dim=index.dim)
    return index.search(q_emb[0], top_k=top_k)

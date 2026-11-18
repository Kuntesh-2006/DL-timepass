"""Allowlisted vector retrieval tool for agent (Rule 8)."""

from typing import Any, Dict
from src.retrieval.index import VectorIndex
from src.retrieval.retrieve import retrieve_relevant_chunks


class RetrievalTool:
    """Read-only textbook and curriculum retrieval tool."""

    def __init__(self, index: VectorIndex, top_k: int = 3):
        self.index = index
        self.top_k = top_k

    def run(self, query: str) -> Dict[str, Any]:
        """Execute dense retrieval query."""
        if not query or not query.strip():
            return {"success": False, "error": "Query cannot be empty"}

        try:
            chunks = retrieve_relevant_chunks(query, self.index, top_k=self.top_k)
            return {"success": True, "results": chunks, "query": query}
        except Exception as e:
            return {"success": False, "error": str(e), "query": query}

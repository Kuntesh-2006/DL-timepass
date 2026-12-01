"""Tool: retrieve_course_material (Phase 9 / Rule 8).

Provides read-only access to the indexed course textbook and lecture material.
Features strict Pydantic validation, top-k capping (max 10), query length limits (max 256 chars),
and topic filtering.
"""

from pathlib import Path
from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel, Field, ValidationError

from src.retrieval.index import VectorIndex
from src.retrieval.rerank import rerank_passages
from src.retrieval.retrieve import BM25Retriever, retrieve_relevant_chunks

MAX_QUERY_LENGTH = 256
MAX_TOP_K = 10


class RetrieveCourseMaterialInput(BaseModel):
    """Pydantic JSON Schema for retrieve_course_material tool."""

    query: str = Field(
        ...,
        min_length=1,
        max_length=MAX_QUERY_LENGTH,
        description=f"Curriculum search question (1 to {MAX_QUERY_LENGTH} characters).",
    )
    top_k: int = Field(
        default=3,
        ge=1,
        le=MAX_TOP_K,
        description=f"Maximum chunks to retrieve (1 to {MAX_TOP_K}).",
    )
    topic: Optional[str] = Field(
        default=None,
        max_length=50,
        description="Optional curriculum topic filter.",
    )
    method: Literal["dense", "bm25", "hybrid"] = Field(
        default="hybrid",
        description="Retrieval strategy: 'dense', 'bm25', or 'hybrid'.",
    )


class RetrieveCourseMaterialTool:
    """Allowlisted read-only curriculum retrieval tool."""

    def __init__(
        self,
        index: Optional[VectorIndex] = None,
        bm25_retriever: Optional[BM25Retriever] = None,
        index_dir: Optional[Path] = None,
    ):
        self.index = index
        self.bm25_retriever = bm25_retriever
        self.index_dir = index_dir or Path("artifacts/vector_index/default")

        # Lazy load default index if not provided
        if self.index is None and self.index_dir.exists():
            try:
                self.index = VectorIndex(dim=384, use_faiss=True)
                self.index.load(self.index_dir)
                if self.bm25_retriever is None and len(self.index.metadata) > 0:
                    self.bm25_retriever = BM25Retriever(self.index.metadata)
                # Pre-warm SentenceTransformer so first tool call never hits per-tool timeout
                from src.retrieval.embed import embed_texts
                embed_texts(["warmup"], dim=self.index.dim)
            except Exception:
                self.index = None

    def run(self, **kwargs) -> Dict[str, Any]:
        """Validate input schema and execute course material search."""
        # 1. Pydantic Schema Validation
        try:
            validated = RetrieveCourseMaterialInput(**kwargs)
        except ValidationError as e:
            return {
                "success": False,
                "error": f"Schema validation error: {str(e)}",
                "validation_error": True,
            }
        except Exception as e:
            return {
                "success": False,
                "error": f"Invalid input parameters: {str(e)}",
                "validation_error": True,
            }

        q = validated.query.strip()
        if not q:
            return {
                "success": False,
                "error": "Query cannot be whitespace-only.",
                "validation_error": True,
            }

        if self.index is None or len(self.index.metadata) == 0:
            return {
                "success": False,
                "error": "Course material vector index is not available or empty.",
                "results": [],
            }

        filters = {"topic": validated.topic} if validated.topic else None

        try:
            candidate_k = min(max(validated.top_k * 3, 10), 20)
            candidates = retrieve_relevant_chunks(
                query=q,
                index=self.index,
                bm25_retriever=self.bm25_retriever,
                method=validated.method,
                top_k=candidate_k,
                filters=filters,
            )
            results = rerank_passages(
                query=q,
                passages=candidates,
                top_k=validated.top_k,
                reranker_type="lightweight",
            )
            # Sanitize and format outputs
            formatted = []
            for r in results:
                formatted.append({
                    "chunk_id": r.get("chunk_id"),
                    "title": r.get("title"),
                    "section": r.get("section"),
                    "score": round(float(r.get("score", 0.0)), 4),
                    "text": r.get("text", "")[:350],
                    "license": r.get("license"),
                })

            return {
                "success": True,
                "query": q,
                "top_k": validated.top_k,
                "topic_filter": validated.topic,
                "method": validated.method,
                "result_count": len(formatted),
                "results": formatted,
            }
        except Exception as e:
            return {
                "success": False,
                "error": f"Retrieval failed: {str(e)}",
                "query": q,
            }

"""Retrieval pipeline: Dense, BM25, and Hybrid RRF Fusion (Phase 8).

Implements:
1. Dense Retrieval (FAISS cosine similarity via declared MiniLM embeddings)
2. Lexical Retrieval (BM25Okapi via rank_bm25)
3. Hybrid Fusion (Reciprocal Rank Fusion - RRF)
"""

import re
from typing import Any, Dict, List, Optional
import numpy as np
from rank_bm25 import BM25Okapi

from src.retrieval.embed import embed_texts
from src.retrieval.index import VectorIndex


def tokenize_for_bm25(text: str) -> List[str]:
    """Tokenize text into lowercase alphanumeric words for BM25."""
    return re.findall(r"\b[a-zA-Z0-9_-]+\b", text.lower())


class BM25Retriever:
    """In-memory BM25 lexical retriever for document chunks."""

    def __init__(self, chunks: List[Dict[str, Any]]):
        self.chunks = list(chunks)
        self.corpus_tokens = [
            tokenize_for_bm25(f"{c.get('title', '')} {c.get('text', '')}")
            for c in self.chunks
        ]
        if self.corpus_tokens and any(len(t) > 0 for t in self.corpus_tokens):
            self.bm25 = BM25Okapi(self.corpus_tokens)
        else:
            self.bm25 = None

    def search(
        self,
        query: str,
        top_k: int = 3,
        filters: Optional[Dict[str, Any]] = None,
    ) -> List[Dict[str, Any]]:
        """Retrieve top-k chunks using BM25 scoring with optional metadata filtering."""
        if not self.bm25 or not query.strip():
            return []

        q_tokens = tokenize_for_bm25(query)
        if not q_tokens:
            return []

        scores = self.bm25.get_scores(q_tokens)
        indices = np.argsort(scores)[::-1]

        results = []
        for idx in indices:
            if scores[idx] <= 0 and len(results) >= top_k:
                break
            chunk = self.chunks[idx]
            # Apply metadata filters if provided
            if filters:
                match = True
                for k, v in filters.items():
                    val = chunk.get(k, chunk.get("source_metadata", {}).get(k))
                    if val != v:
                        match = False
                        break
                if not match:
                    continue

            res = dict(chunk)
            res["score"] = float(scores[idx])
            res["retrieval_method"] = "bm25"
            results.append(res)
            if len(results) >= top_k:
                break

        return results


def retrieve_dense(
    query: str,
    index: VectorIndex,
    top_k: int = 3,
    filters: Optional[Dict[str, Any]] = None,
) -> List[Dict[str, Any]]:
    """Execute dense semantic vector retrieval."""
    if not query.strip():
        return []
    q_emb = embed_texts([query], dim=index.dim)
    results = index.search(q_emb[0], top_k=top_k, filters=filters)
    for r in results:
        r["retrieval_method"] = "dense"
    return results


def retrieve_bm25(
    query: str,
    bm25_retriever: BM25Retriever,
    top_k: int = 3,
    filters: Optional[Dict[str, Any]] = None,
) -> List[Dict[str, Any]]:
    """Execute BM25 lexical keyword retrieval."""
    return bm25_retriever.search(query, top_k=top_k, filters=filters)


def retrieve_hybrid_rrf(
    query: str,
    index: VectorIndex,
    bm25_retriever: BM25Retriever,
    top_k: int = 3,
    rrf_k: int = 60,
    filters: Optional[Dict[str, Any]] = None,
    candidate_multiplier: int = 4,
) -> List[Dict[str, Any]]:
    """Execute hybrid retrieval combining dense and BM25 via Reciprocal Rank Fusion (RRF).

    Formula:
        RRF_score(d) = sum(1 / (rrf_k + rank_m(d))) for m in {dense, bm25}
    """
    n_candidates = max(top_k * candidate_multiplier, 20)

    dense_candidates = retrieve_dense(query, index, top_k=n_candidates, filters=filters)
    bm25_candidates = retrieve_bm25(query, bm25_retriever, top_k=n_candidates, filters=filters)

    rrf_scores: Dict[str, float] = {}
    chunk_map: Dict[str, Dict[str, Any]] = {}
    dense_ranks: Dict[str, int] = {}
    bm25_ranks: Dict[str, int] = {}

    # Rank dense candidates
    for rank, item in enumerate(dense_candidates, start=1):
        cid = item.get("chunk_id", str(rank))
        chunk_map[cid] = item
        dense_ranks[cid] = rank
        rrf_scores[cid] = rrf_scores.get(cid, 0.0) + (1.0 / (rrf_k + rank))

    # Rank BM25 candidates
    for rank, item in enumerate(bm25_candidates, start=1):
        cid = item.get("chunk_id", str(rank))
        if cid not in chunk_map:
            chunk_map[cid] = item
        bm25_ranks[cid] = rank
        rrf_scores[cid] = rrf_scores.get(cid, 0.0) + (1.0 / (rrf_k + rank))

    # Sort chunks by fused RRF score
    sorted_cids = sorted(rrf_scores.keys(), key=lambda cid: rrf_scores[cid], reverse=True)

    fused_results: List[Dict[str, Any]] = []
    for cid in sorted_cids[:top_k]:
        item = dict(chunk_map[cid])
        item["score"] = float(rrf_scores[cid])
        item["rrf_score"] = float(rrf_scores[cid])
        item["dense_rank"] = dense_ranks.get(cid)
        item["bm25_rank"] = bm25_ranks.get(cid)
        item["retrieval_method"] = "hybrid_rrf"
        fused_results.append(item)

    return fused_results


def retrieve_relevant_chunks(
    query: str,
    index: VectorIndex,
    bm25_retriever: Optional[BM25Retriever] = None,
    method: str = "dense",
    top_k: int = 3,
    filters: Optional[Dict[str, Any]] = None,
) -> List[Dict[str, Any]]:
    """Unified retrieval interface supporting dense, bm25, or hybrid methods."""
    if method == "bm25":
        if bm25_retriever is None:
            raise ValueError("bm25_retriever must be provided for method='bm25'")
        return retrieve_bm25(query, bm25_retriever, top_k=top_k, filters=filters)
    elif method == "hybrid":
        if bm25_retriever is None:
            # Fall back to dense if BM25 index unavailable
            return retrieve_dense(query, index, top_k=top_k, filters=filters)
        return retrieve_hybrid_rrf(query, index, bm25_retriever, top_k=top_k, filters=filters)
    else:
        # Default dense
        return retrieve_dense(query, index, top_k=top_k, filters=filters)


if __name__ == "__main__":
    import argparse
    from src.tools.retrieve_course_material import RetrieveCourseMaterialTool

    parser = argparse.ArgumentParser(description="Course Material Retrieval Demo")
    parser.add_argument("--query", type=str, default="What is AdaBoost and ensemble learning?", help="Query text")
    parser.add_argument("--top_k", type=int, default=2, help="Number of chunks")
    parser.add_argument("--method", type=str, default="bm25", choices=["dense", "bm25", "hybrid"])
    args = parser.parse_args()

    print("=" * 60)
    print("COURSE MATERIAL RETRIEVAL DEMO")
    print("=" * 60)
    print(f"Query: \"{args.query}\"")
    print(f"Method: {args.method} | Top-K: {args.top_k}\n")

    tool = RetrieveCourseMaterialTool()
    res = tool.run(query=args.query, top_k=args.top_k, method=args.method)

    if res.get("success"):
        for i, chunk in enumerate(res.get("results", []), start=1):
            title = chunk.get("title", "Textbook")
            cid = chunk.get("chunk_id", f"chunk_{i}")
            print(f"[{i}] [{title} | {cid}] (Score: {chunk.get('score', 0.0):.4f})")
            print(f"    Passage: {chunk.get('text', '')[:180]}...\n")
    else:
        print(f"Error: {res.get('error')}")
    print("=" * 60)


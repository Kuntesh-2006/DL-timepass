"""Retrieval-Augmented Generation (RAG) indexing and retrieval components (Phase 8)."""

from src.retrieval.chunk import chunk_text, extract_section_title
from src.retrieval.embed import embed_texts, get_embedding_model
from src.retrieval.index import VectorIndex
from src.retrieval.prompt_builder import build_rag_prompt, format_citation_display
from src.retrieval.rerank import rerank_passages, rerank_cross_encoder, rerank_lightweight
from src.retrieval.retrieve import (
    BM25Retriever,
    retrieve_bm25,
    retrieve_dense,
    retrieve_hybrid_rrf,
    retrieve_relevant_chunks,
)
from src.retrieval.m3_pipeline import run_m3_pipeline

__all__ = [
    "chunk_text",
    "extract_section_title",
    "embed_texts",
    "get_embedding_model",
    "VectorIndex",
    "BM25Retriever",
    "retrieve_bm25",
    "retrieve_dense",
    "retrieve_hybrid_rrf",
    "retrieve_relevant_chunks",
    "rerank_passages",
    "rerank_cross_encoder",
    "rerank_lightweight",
    "build_rag_prompt",
    "format_citation_display",
    "run_m3_pipeline",
]

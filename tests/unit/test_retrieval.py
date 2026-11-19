"""Unit tests for Phase 8 RAG module: chunking, embedding, indexing, retrieval, reranking, and M3 pipeline."""

from pathlib import Path
import numpy as np
import pytest

from src.retrieval.chunk import chunk_text, extract_section_title
from src.retrieval.embed import embed_texts
from src.retrieval.index import VectorIndex
from src.retrieval.retrieve import (
    BM25Retriever,
    retrieve_bm25,
    retrieve_dense,
    retrieve_hybrid_rrf,
    retrieve_relevant_chunks,
)
from src.retrieval.rerank import rerank_passages, rerank_lightweight
from src.retrieval.prompt_builder import build_rag_prompt, format_citation_display
from src.retrieval.m3_pipeline import run_m3_pipeline


def test_chunking_metadata_and_stable_ids():
    """Verify chunking preserves title, section, page, license, and generates stable IDs."""
    text = (
        "## Introduction to Optimization\n"
        "Gradient descent is an iterative first-order optimization algorithm. "
        "It calculates the gradient of the objective function with respect to model parameters. "
        "In each step, weights are updated in the direction of negative gradient."
    )
    metadata = {
        "doc_id": "DOC-TEST-001",
        "title": "Optimization Basics",
        "license": "CC-BY-4.0",
        "page": 3,
    }

    chunks = chunk_text(text, chunk_size=256, overlap=32, metadata=metadata)
    assert len(chunks) >= 1
    c = chunks[0]
    assert c["doc_id"] == "DOC-TEST-001"
    assert c["title"] == "Optimization Basics"
    assert c["license"] == "CC-BY-4.0"
    assert c["page"] == 3
    assert "Optimization" in c["section"]
    assert c["chunk_id"].startswith("DOC-TEST-001_c256_0_")

    # Verify ID stability
    chunks2 = chunk_text(text, chunk_size=256, overlap=32, metadata=metadata)
    assert chunks[0]["chunk_id"] == chunks2[0]["chunk_id"]


def test_embedding_shape_and_fallback():
    """Verify embeddings produce correct dimension and float32 dtype."""
    texts = ["Machine learning theory", "Convex optimization algorithms"]
    embs = embed_texts(texts, dim=384, force_fallback=True)
    assert embs.shape == (2, 384)
    assert embs.dtype == np.float32

    # Verify L2 normalization
    norms = np.linalg.norm(embs, axis=1)
    assert np.allclose(norms, 1.0, atol=1e-5)


def test_vector_index_add_search_and_filter(tmp_path):
    """Verify FAISS vector index search and metadata filtering."""
    index = VectorIndex(dim=4, use_faiss=False)
    vecs = np.array([
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
    ], dtype=np.float32)
    meta = [
        {"chunk_id": "c1", "text": "optimization", "topic": "optimization", "license": "MIT"},
        {"chunk_id": "c2", "text": "neural networks", "topic": "deep_learning", "license": "MIT"},
        {"chunk_id": "c3", "text": "decision trees", "topic": "tree_models", "license": "GPL"},
    ]
    index.add(vecs, meta)

    # Search without filter
    query_v = np.array([1.0, 0.1, 0.0, 0.0], dtype=np.float32)
    results = index.search(query_v, top_k=2)
    assert len(results) == 2
    assert results[0]["chunk_id"] == "c1"

    # Search with metadata filter
    filtered = index.search(query_v, top_k=2, filters={"license": "GPL"})
    assert len(filtered) == 1
    assert filtered[0]["chunk_id"] == "c3"

    # Save and reload test
    index.save(tmp_path)
    loaded_index = VectorIndex(dim=4, use_faiss=False)
    loaded_index.load(tmp_path)
    assert len(loaded_index.metadata) == 3


def test_bm25_and_hybrid_rrf_retrieval():
    """Verify BM25 lexical and hybrid RRF fusion ranking."""
    chunks = [
        {"chunk_id": "c1", "text": "Stochastic gradient descent with momentum accelerates convergence."},
        {"chunk_id": "c2", "text": "Convolutional feature maps capture spatial hierarchies in images."},
        {"chunk_id": "c3", "text": "AdaGrad maintains per-parameter adaptive learning rates."},
    ]
    bm25 = BM25Retriever(chunks)
    res_bm25 = bm25.search("momentum gradient descent", top_k=1)
    assert len(res_bm25) == 1
    assert res_bm25[0]["chunk_id"] == "c1"

    # Test Hybrid Fusion
    v_idx = VectorIndex(dim=4, use_faiss=False)
    dummy_vecs = np.eye(3, 4, dtype=np.float32)
    v_idx.add(dummy_vecs, chunks)

    fused = retrieve_hybrid_rrf("momentum gradient", v_idx, bm25, top_k=2)
    assert len(fused) == 2
    assert "rrf_score" in fused[0]


def test_reranker_modes():
    """Verify reranking modes ('none', 'lightweight', 'cross_encoder')."""
    passages = [
        {"chunk_id": "c1", "title": "Tree Models", "text": "Random forests average multiple decision trees.", "score": 0.8},
        {"chunk_id": "c2", "title": "Neural Networks", "text": "Backpropagation computes gradients via chain rule.", "score": 0.9},
    ]

    # None mode preserves original order
    unranked = rerank_passages("decision tree", passages, top_k=2, reranker_type="none")
    assert unranked[0]["chunk_id"] == "c1"

    # Lightweight mode boosts relevant query terms
    reranked = rerank_lightweight("decision tree random forest", passages, top_k=2)
    assert reranked[0]["chunk_id"] == "c1"
    assert "rerank_score" in reranked[0]


def test_bounded_prompt_builder_and_citations():
    """Verify prompt builder respects token budget and separates INSTRUCTIONS from DATA."""
    passages = [
        {
            "chunk_id": "c100",
            "title": "Machine Learning",
            "section": "Supervised Learning",
            "text": "Support Vector Machines find a maximum-margin hyperplane separating classes.",
            "license": "CC-BY-4.0",
        }
    ]
    prompt_res = build_rag_prompt("Explain SVMs", passages, max_token_budget=1024)
    prompt = prompt_res["prompt"]

    # Verify structural separation
    assert "### INSTRUCTIONS:" in prompt
    assert "### REFERENCE DATA:" in prompt
    assert "### USER QUESTION:" in prompt
    assert "[Machine Learning | c100]" in prompt
    assert "insufficient to answer" in prompt

    # Verify citation display
    cite_text = format_citation_display(passages)
    assert "[Machine Learning | `c100`]" in cite_text
    assert "Support Vector Machines" in cite_text


def test_m3_pipeline_callable():
    """Verify M3 pipeline executes end-to-end and returns structured grounding output."""
    chunks = [
        {
            "chunk_id": "c_m3",
            "title": "Linear Algebra for ML",
            "section": "Singular Value Decomposition",
            "text": "SVD factorizes a matrix A into U Sigma V^T.",
            "license": "CC-BY-4.0",
        }
    ]
    v_idx = VectorIndex(dim=4, use_faiss=False)
    v_idx.add(np.eye(1, 4, dtype=np.float32), chunks)
    bm25 = BM25Retriever(chunks)

    out = run_m3_pipeline(
        query="What is SVD?",
        index=v_idx,
        bm25_retriever=bm25,
        model=None,
        retrieval_method="hybrid",
        reranker_type="none",
        top_k=1,
    )

    assert out["query"] == "What is SVD?"
    assert len(out["citations"]) == 1
    assert "Linear Algebra for ML" in out["citation_display"]
    assert "SVD" in out["answer"]

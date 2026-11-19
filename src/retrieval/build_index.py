"""Index Builder for Educational RAG System (Phase 8).

Builds FAISS dense indices and BM25 retrievers across chunk sizes (256, 512, 1024)
from clean domain and code documents in data/processed/train.jsonl.
Target chunk count: 500 to 5,000 chunks (Phase 8 Acceptance Criteria).
"""

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path
from typing import Dict, List, Any

# Ensure repo root in sys.path
repo_root = Path(__file__).resolve().parent.parent.parent
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))

from src.retrieval.chunk import chunk_text
from src.retrieval.embed import embed_texts
from src.retrieval.index import VectorIndex


def load_domain_documents(train_jsonl_path: Path, max_docs: int = 500) -> List[Dict[str, Any]]:
    """Load clean domain and code documents from pretraining corpus."""
    docs = []
    with open(train_jsonl_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            # Prioritize domain stream (textbooks, CS/ML theory, stats) and code docs
            if rec.get("stream") in ("domain", "code"):
                # Clean text length sanity check
                if len(rec.get("text", "").split()) >= 80:
                    docs.append(rec)
                    if len(docs) >= max_docs:
                        break
    return docs


def build_and_save_index(
    chunks: List[Dict[str, Any]],
    output_dir: Path,
    batch_size: int = 64,
    dim: int = 384,
) -> VectorIndex:
    """Compute MiniLM embeddings, construct FAISS index, and persist to disk."""
    output_dir.mkdir(parents=True, exist_ok=True)
    texts = [c["text"] for c in chunks]

    print(f"  • Computing dense embeddings for {len(texts):,} chunks using declared MiniLM...")
    t0 = time.time()
    embeddings = embed_texts(texts, dim=dim, batch_size=batch_size)
    elapsed = time.time() - t0
    print(f"    Done in {elapsed:.2f}s ({len(texts)/max(elapsed, 0.001):.1f} chunks/sec)")

    index = VectorIndex(dim=dim, use_faiss=True)
    index.add(embeddings, chunks)
    index.save(output_dir)

    # Compute manifest hash
    meta_bytes = (output_dir / "metadata.json").read_bytes()
    meta_hash = hashlib.sha256(meta_bytes).hexdigest()

    manifest = {
        "index_dir": str(output_dir),
        "chunk_count": len(chunks),
        "embedding_model": "sentence-transformers/all-MiniLM-L6-v2",
        "embedding_dim": dim,
        "metadata_sha256": meta_hash,
        "built_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    with open(output_dir / "index_manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)

    return index


def run_build(
    data_path: str = "data/processed/train.jsonl",
    output_base: str = "artifacts/vector_index",
    target_chunks: int = 1500,
):
    print("======================================================================")
    print("🚀 EXECUTING PHASE 8 RAG INDEX BUILD (500–5,000 CHUNKS ACCEPTANCE)")
    print("======================================================================")

    data_file = repo_root / data_path
    if not data_file.exists():
        raise FileNotFoundError(f"Processed corpus not found at: {data_file}")

    print(f"Loading domain documents from: {data_file}")
    docs = load_domain_documents(data_file, max_docs=400)
    print(f"Loaded {len(docs):,} high-quality domain documents.")

    base_dir = repo_root / output_base

    # 1. Build Primary 512-token Index
    print("\n[1/3] Building Primary Index (Chunk Size = 512 tokens)...")
    chunks_512 = []
    for d in docs:
        c_list = chunk_text(d["text"], chunk_size=512, metadata=d)
        chunks_512.extend(c_list)
        if len(chunks_512) >= target_chunks:
            break

    print(f"Generated {len(chunks_512):,} chunks of size 512.")
    primary_dir = base_dir / "default"
    build_and_save_index(chunks_512, primary_dir)

    # 2. Build 256-token Index (For Compulsory Chunk Size Experiment)
    print("\n[2/3] Building Comparison Index (Chunk Size = 256 tokens)...")
    chunks_256 = []
    for d in docs:
        c_list = chunk_text(d["text"], chunk_size=256, metadata=d)
        chunks_256.extend(c_list)
        if len(chunks_256) >= target_chunks:
            break

    print(f"Generated {len(chunks_256):,} chunks of size 256.")
    build_and_save_index(chunks_256, base_dir / "size_256")

    # 3. Build 1024-token Index (For Compulsory Chunk Size Experiment)
    print("\n[3/3] Building Comparison Index (Chunk Size = 1024 tokens)...")
    chunks_1024 = []
    for d in docs:
        c_list = chunk_text(d["text"], chunk_size=1024, metadata=d)
        chunks_1024.extend(c_list)
        if len(chunks_1024) >= min(target_chunks, 1000):
            break

    print(f"Generated {len(chunks_1024):,} chunks of size 1024.")
    build_and_save_index(chunks_1024, base_dir / "size_1024")

    print("\n======================================================================")
    print("✅ ALL RAG INDICES BUILT AND PERSISTED SUCCESSFULLY")
    print(f"   Primary (512 tokens):  {len(chunks_512):,} chunks -> {primary_dir}")
    print(f"   Comparison (256):      {len(chunks_256):,} chunks -> {base_dir / 'size_256'}")
    print(f"   Comparison (1024):     {len(chunks_1024):,} chunks -> {base_dir / 'size_1024'}")
    print("======================================================================")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build RAG vector indices")
    parser.add_argument("--data-path", type=str, default="data/processed/train.jsonl")
    parser.add_argument("--output-base", type=str, default="artifacts/vector_index")
    parser.add_argument("--target-chunks", type=int, default=1500)
    args = parser.parse_args()
    run_build(args.data_path, args.output_base, args.target_chunks)

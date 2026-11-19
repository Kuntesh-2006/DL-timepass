"""Vector index management using FAISS with metadata filtering (Phase 8).

Implements FAISS IndexFlatIP (cosine similarity on L2-normalized embeddings)
with persistent storage, metadata tracking, and attribute-based metadata filtering.
"""

import json
from pathlib import Path
from typing import Any, Dict, List, Optional
import numpy as np

try:
    import faiss
    FAISS_AVAILABLE = True
except ImportError:
    FAISS_AVAILABLE = False


class VectorIndex:
    """FAISS-powered vector index with metadata filtering and cosine similarity."""

    def __init__(self, dim: int = 384, use_faiss: bool = True):
        self.dim = dim
        self.use_faiss = use_faiss and FAISS_AVAILABLE
        self.faiss_index = faiss.IndexFlatIP(dim) if self.use_faiss else None
        self.embeddings: np.ndarray = np.zeros((0, dim), dtype=np.float32)
        self.metadata: List[Dict[str, Any]] = []

    def add(self, embeddings: np.ndarray, metadata: List[Dict[str, Any]]):
        """Add vectors and their associated passage metadata."""
        assert embeddings.shape[0] == len(metadata), "Embeddings and metadata count mismatch"
        if len(metadata) == 0:
            return

        embs = embeddings.astype(np.float32)
        # Ensure L2 normalization for cosine similarity inner product
        norms = np.linalg.norm(embs, axis=1, keepdims=True)
        norms[norms == 0] = 1.0
        embs = embs / norms

        if self.use_faiss and self.faiss_index is not None:
            self.faiss_index.add(embs)

        if len(self.metadata) == 0:
            self.embeddings = embs
        else:
            self.embeddings = np.vstack([self.embeddings, embs])
        self.metadata.extend(metadata)

    def search(
        self,
        query_embedding: np.ndarray,
        top_k: int = 3,
        filters: Optional[Dict[str, Any]] = None,
    ) -> List[Dict[str, Any]]:
        """Search top-k most similar passages using cosine similarity with optional metadata filters.

        Args:
            query_embedding: Query vector of shape (dim,) or (1, dim).
            top_k: Number of nearest chunks to return.
            filters: Key-value metadata criteria (e.g. {"topic": "deep_learning", "source_id": "SRC-DOM-001"}).

        Returns:
            List of matching chunk dictionaries sorted by descending similarity score.
        """
        if len(self.metadata) == 0 or self.embeddings.shape[0] == 0:
            return []

        q = query_embedding.reshape(1, -1).astype(np.float32)
        q_norm = np.linalg.norm(q)
        if q_norm > 0:
            q = q / q_norm

        # Case 1: No filters and FAISS available -> fast path
        if not filters and self.use_faiss and self.faiss_index is not None and self.faiss_index.ntotal == len(self.metadata):
            D, I = self.faiss_index.search(q, min(top_k, len(self.metadata)))
            results = []
            for score, idx in zip(D[0], I[0]):
                if idx >= 0 and idx < len(self.metadata):
                    res = dict(self.metadata[idx])
                    res["score"] = float(score)
                    results.append(res)
            return results

        # Case 2: Metadata filtering or numpy fallback
        matching_indices = []
        for idx, m in enumerate(self.metadata):
            match = True
            if filters:
                for k, v in filters.items():
                    val = m.get(k, m.get("source_metadata", {}).get(k))
                    if val != v:
                        match = False
                        break
            if match:
                matching_indices.append(idx)

        if not matching_indices:
            return []

        cand_embs = self.embeddings[matching_indices]
        sims = np.dot(cand_embs, q.T).flatten()

        sorted_local = np.argsort(sims)[::-1][:top_k]
        results = []
        for loc_idx in sorted_local:
            global_idx = matching_indices[loc_idx]
            res = dict(self.metadata[global_idx])
            res["score"] = float(sims[loc_idx])
            results.append(res)
        return results

    def save(self, output_dir: Path):
        """Save index embeddings, metadata, and FAISS index to disk."""
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        np.save(out / "embeddings.npy", self.embeddings)

        if self.use_faiss and self.faiss_index is not None:
            faiss.write_index(self.faiss_index, str(out / "index.faiss"))

        with open(out / "metadata.json", "w", encoding="utf-8") as f:
            json.dump(self.metadata, f, indent=2)

    def load(self, input_dir: Path):
        """Load index from disk."""
        inp = Path(input_dir)
        self.embeddings = np.load(inp / "embeddings.npy")
        with open(inp / "metadata.json", "r", encoding="utf-8") as f:
            self.metadata = json.load(f)

        faiss_file = inp / "index.faiss"
        if self.use_faiss and faiss_file.exists():
            self.faiss_index = faiss.read_index(str(faiss_file))
        elif self.use_faiss and len(self.embeddings) > 0:
            self.faiss_index = faiss.IndexFlatIP(self.dim)
            self.faiss_index.add(self.embeddings.astype(np.float32))

"""Vector index management using cosine similarity or FAISS."""

import json
from pathlib import Path
from typing import Any, Dict, List
import numpy as np


class VectorIndex:
    """In-memory cosine similarity and FAISS vector index."""

    def __init__(self, dim: int = 384):
        self.dim = dim
        self.embeddings: np.ndarray = np.zeros((0, dim), dtype=np.float32)
        self.metadata: List[Dict[str, Any]] = []

    def add(self, embeddings: np.ndarray, metadata: List[Dict[str, Any]]):
        """Add vectors and their associated passage metadata."""
        assert embeddings.shape[0] == len(metadata), "Embeddings and metadata count mismatch"
        if len(self.metadata) == 0:
            self.embeddings = embeddings.astype(np.float32)
        else:
            self.embeddings = np.vstack([self.embeddings, embeddings.astype(np.float32)])
        self.metadata.extend(metadata)

    def search(self, query_embedding: np.ndarray, top_k: int = 3) -> List[Dict[str, Any]]:
        """Search top-k most similar passages using cosine similarity."""
        if len(self.metadata) == 0 or self.embeddings.shape[0] == 0:
            return []

        q = query_embedding.reshape(1, -1)
        q_norm = q / (np.linalg.norm(q, axis=1, keepdims=True) + 1e-9)
        e_norm = self.embeddings / (np.linalg.norm(self.embeddings, axis=1, keepdims=True) + 1e-9)

        sims = np.dot(e_norm, q_norm.T).flatten()
        top_indices = np.argsort(sims)[::-1][:top_k]

        results = []
        for idx in top_indices:
            res = dict(self.metadata[idx])
            res["score"] = float(sims[idx])
            results.append(res)
        return results

    def save(self, output_dir: Path):
        """Save index embeddings and metadata to disk."""
        out = Path(output_dir)
        out.mkdir(parents=True, exist_ok=True)
        np.save(out / "embeddings.npy", self.embeddings)
        with open(out / "metadata.json", "w", encoding="utf-8") as f:
            json.dump(self.metadata, f, indent=2)

    def load(self, input_dir: Path):
        """Load index from disk."""
        inp = Path(input_dir)
        self.embeddings = np.load(inp / "embeddings.npy")
        with open(inp / "metadata.json", "r", encoding="utf-8") as f:
            self.metadata = json.load(f)

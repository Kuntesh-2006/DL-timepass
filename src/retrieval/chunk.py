"""Document chunking with sliding window and stride."""

from typing import Any, Dict, List


def chunk_text(
    text: str,
    chunk_size: int = 256,
    overlap: int = 32,
    metadata: Dict[str, Any] = None,
) -> List[Dict[str, Any]]:
    """Split text into overlapping chunks while preserving document metadata."""
    words = text.split()
    if not words:
        return []

    metadata = metadata or {}
    chunks: List[Dict[str, Any]] = []
    step = max(chunk_size - overlap, 1)

    for i in range(0, len(words), step):
        chunk_words = words[i : i + chunk_size]
        chunk_str = " ".join(chunk_words)
        chunk_obj = {
            "chunk_id": f"{metadata.get('source_id', 'doc')}_chunk_{len(chunks)}",
            "text": chunk_str,
            "word_count": len(chunk_words),
            "start_word_idx": i,
            "end_word_idx": i + len(chunk_words),
            "source_metadata": metadata,
        }
        chunks.append(chunk_obj)
        if i + chunk_size >= len(words):
            break

    return chunks

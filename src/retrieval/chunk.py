"""Document chunking with proportional sliding window and metadata preservation (Phase 8).

Supports chunk sizes 256, 512, 1024 with proportional overlap (12.5% default),
extracts section/page/license metadata, and generates deterministic stable chunk IDs.
"""

import hashlib
import re
from pathlib import Path
from typing import Any, Dict, List, Optional
from tokenizers import Tokenizer

# Cache project tokenizer
_TOKENIZER: Optional[Tokenizer] = None


def get_tokenizer() -> Optional[Tokenizer]:
    """Retrieve or cache project BPE tokenizer if available."""
    global _TOKENIZER
    if _TOKENIZER is None:
        tok_path = Path("artifacts/tokenizer/bpe_16k/tokenizer.json")
        if tok_path.exists():
            try:
                _TOKENIZER = Tokenizer.from_file(str(tok_path))
            except Exception:
                _TOKENIZER = None
    return _TOKENIZER


def extract_section_title(text: str) -> str:
    """Extract first markdown heading or section header from text, if present."""
    match = re.search(r"^(?:#{1,4}\s+|[0-9]+(?:\.[0-9]+)*\s+)([^\n]+)", text, re.MULTILINE)
    if match:
        return match.group(1).strip()
    return "General"


def chunk_text(
    text: str,
    chunk_size: int = 256,
    overlap: Optional[int] = None,
    metadata: Optional[Dict[str, Any]] = None,
    use_tokens: bool = True,
) -> List[Dict[str, Any]]:
    """Split document text into overlapping chunks while preserving rich provenance metadata.

    Args:
        text: Source document text to segment.
        chunk_size: Target window size (256, 512, or 1024).
        overlap: Token overlap. If None, proportional overlap of ~12.5% (chunk_size // 8) is used.
        metadata: Document provenance metadata (title, section, page, license, doc_id, source_id).
        use_tokens: Whether to chunk using BPE token boundaries (falls back to words).

    Returns:
        List of chunk dictionaries with stable chunk IDs and preserved metadata.
    """
    if not text or not text.strip():
        return []

    metadata = dict(metadata or {})
    doc_id = metadata.get("doc_id", metadata.get("id", metadata.get("source_id", "doc_0001")))
    title = metadata.get("title", "Untitled Document")
    doc_license = metadata.get("license", "CC-BY-4.0")
    page = metadata.get("page", 1)

    # Proportional overlap: ~12.5% of chunk_size (32 for 256, 64 for 512, 128 for 1024)
    if overlap is None:
        overlap = max(chunk_size // 8, 16)
    step = max(chunk_size - overlap, 1)

    tok = get_tokenizer() if use_tokens else None
    chunks: List[Dict[str, Any]] = []

    if tok is not None:
        encoding = tok.encode(text)
        token_ids = encoding.ids
        total_tokens = len(token_ids)

        if total_tokens == 0:
            return []

        chunk_idx = 0
        for start_idx in range(0, total_tokens, step):
            end_idx = min(start_idx + chunk_size, total_tokens)
            sub_ids = token_ids[start_idx:end_idx]
            chunk_str = tok.decode(sub_ids)

            # Detect specific section in chunk if not in metadata
            section = metadata.get("section") or extract_section_title(chunk_str)

            # Deterministic stable chunk ID: doc_id + chunk_size + index + sha256_prefix
            content_sha = hashlib.sha256(chunk_str.encode("utf-8")).hexdigest()[:8]
            stable_id = f"{doc_id}_c{chunk_size}_{chunk_idx}_{content_sha}"

            chunk_obj = {
                "chunk_id": stable_id,
                "doc_id": doc_id,
                "title": title,
                "section": section,
                "page": page,
                "license": doc_license,
                "text": chunk_str,
                "chunk_size": chunk_size,
                "token_count": len(sub_ids),
                "word_count": len(chunk_str.split()),
                "start_token_idx": start_idx,
                "end_token_idx": end_idx,
                "source_metadata": metadata,
            }
            chunks.append(chunk_obj)
            chunk_idx += 1

            if end_idx >= total_tokens:
                break
    else:
        # Whitespace word fallback
        words = text.split()
        total_words = len(words)
        if total_words == 0:
            return []

        chunk_idx = 0
        for start_idx in range(0, total_words, step):
            end_idx = min(start_idx + chunk_size, total_words)
            chunk_words = words[start_idx:end_idx]
            chunk_str = " ".join(chunk_words)

            section = metadata.get("section") or extract_section_title(chunk_str)
            content_sha = hashlib.sha256(chunk_str.encode("utf-8")).hexdigest()[:8]
            stable_id = f"{doc_id}_c{chunk_size}_{chunk_idx}_{content_sha}"

            chunk_obj = {
                "chunk_id": stable_id,
                "doc_id": doc_id,
                "title": title,
                "section": section,
                "page": page,
                "license": doc_license,
                "text": chunk_str,
                "chunk_size": chunk_size,
                "token_count": len(chunk_words),
                "word_count": len(chunk_words),
                "start_token_idx": start_idx,
                "end_token_idx": end_idx,
                "source_metadata": metadata,
            }
            chunks.append(chunk_obj)
            chunk_idx += 1

            if end_idx >= total_words:
                break

    return chunks

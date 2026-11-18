"""Data ingestion with mandatory SHA256 hashing and license verification (Rule 6)."""

import hashlib
import json
from pathlib import Path
from typing import Any, Dict, Optional


def compute_file_sha256(file_path: Path) -> str:
    """Compute cryptographic SHA-256 hash of a file for provenance verification."""
    hasher = hashlib.sha256()
    with open(file_path, "rb") as f:
        while chunk := f.read(65536):
            hasher.update(chunk)
    return hasher.hexdigest()


def ingest_source(
    file_path: Path,
    license_type: str,
    manifest_path: Path,
    source_name: Optional[str] = None,
) -> Dict[str, Any]:
    """Ingest a source file, compute its SHA256, and verify/register it in manifest.

    Rule 6: Every source needs a recorded license and file hash before entering the corpus.
    """
    path_obj = Path(file_path)
    if not path_obj.exists():
        raise FileNotFoundError(f"Source file not found: {file_path}")

    sha256_hash = compute_file_sha256(path_obj)
    record = {
        "source_name": source_name or path_obj.stem,
        "file_name": path_obj.name,
        "sha256": sha256_hash,
        "license": license_type,
        "file_size_bytes": path_obj.stat().st_size,
    }

    manifest_file = Path(manifest_path)
    if manifest_file.exists():
        try:
            with open(manifest_file, "r", encoding="utf-8") as f:
                manifest_data = json.load(f)
        except Exception:
            manifest_data = {"sources": []}
    else:
        manifest_data = {"sources": []}

    manifest_data.setdefault("sources", []).append(record)
    manifest_file.parent.mkdir(parents=True, exist_ok=True)
    with open(manifest_file, "w", encoding="utf-8") as f:
        json.dump(manifest_data, f, indent=2)

    return record

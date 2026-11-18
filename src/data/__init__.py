"""Data ingestion, cleaning, deduplication, and document-level splitting module."""

from src.data.clean import clean_text
from src.data.deduplicate import deduplicate_documents
from src.data.ingest import compute_file_sha256, ingest_source
from src.data.split import document_level_split

__all__ = [
    "compute_file_sha256",
    "ingest_source",
    "clean_text",
    "deduplicate_documents",
    "document_level_split",
]

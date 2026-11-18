"""Data ingestion, cleaning, deduplication, splitting, and loading modules."""

__all__ = [
    "compute_file_sha256",
    "validate_license",
    "make_immutable",
    "add_source_to_register",
    "verify_source_register",
    "list_source_register",
    "ingest_source",
    "clean_text",
    "deduplicate_documents",
    "document_level_split",
    "load_wikitext103_raw",
    "stream_fineweb_edu_sample",
    "load_sciq",
    "load_ai2_arc",
    "load_local_course_notes",
]


def __getattr__(name: str):
    if name in (
        "compute_file_sha256",
        "validate_license",
        "make_immutable",
        "add_source_to_register",
        "verify_source_register",
        "list_source_register",
        "ingest_source",
    ):
        import src.data.ingest as _ingest
        return getattr(_ingest, name)
    elif name in (
        "load_ai2_arc",
        "load_local_course_notes",
        "load_sciq",
        "load_wikitext103_raw",
        "stream_fineweb_edu_sample",
    ):
        import src.data.loaders as _loaders
        return getattr(_loaders, name)
    elif name == "clean_text":
        import src.data.clean as _clean
        return getattr(_clean, name)
    elif name == "deduplicate_documents":
        import src.data.deduplicate as _dedup
        return getattr(_dedup, name)
    elif name == "document_level_split":
        import src.data.split as _split
        return getattr(_split, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

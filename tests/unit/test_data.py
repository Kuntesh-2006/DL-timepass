"""Unit tests for data pipeline and document-level splitting (Rules 6 & 7)."""

from src.data.clean import clean_text
from src.data.deduplicate import deduplicate_documents
from src.data.ingest import compute_file_sha256, ingest_source
from src.data.split import document_level_split


def test_text_cleaning():
    raw = "  Gradient \t descent \n\n\n\n optimizes   loss.  "
    cleaned = clean_text(raw)
    assert cleaned == "Gradient descent\n\noptimizes loss."


def test_deduplication():
    docs = [
        {"id": "1", "text": "Identical ML text"},
        {"id": "2", "text": "Identical ML text"},
        {"id": "3", "text": "Distinct text content"},
    ]
    unique = deduplicate_documents(docs)
    assert len(unique) == 2


def test_document_level_split():
    """Verify document-level splitting prior to chunking (Rule 7)."""
    docs = [{"id": f"doc_{i}", "text": f"Machine Learning document content {i}"} for i in range(100)]
    train, val, test = document_level_split(docs, 0.8, 0.1, 0.1, seed=42)
    assert len(train) == 80
    assert len(val) == 10
    assert len(test) == 10

    # Verify zero leakage across splits
    train_ids = {d["id"] for d in train}
    val_ids = {d["id"] for d in val}
    test_ids = {d["id"] for d in test}
    assert train_ids.isdisjoint(val_ids)
    assert train_ids.isdisjoint(test_ids)
    assert val_ids.isdisjoint(test_ids)


def test_ingest_and_hash(tmp_path):
    """Verify Rule 6: Source license and SHA256 recorded."""
    sample_file = tmp_path / "lecture.txt"
    sample_file.write_text("Lecture on Neural Networks", encoding="utf-8")
    manifest = tmp_path / "manifest.json"

    record = ingest_source(sample_file, license_type="CC-BY-4.0", manifest_path=manifest)
    assert record["sha256"] == compute_file_sha256(sample_file)
    assert record["license"] == "CC-BY-4.0"

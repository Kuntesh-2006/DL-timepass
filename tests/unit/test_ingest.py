"""Unit tests for Phase 1 data ingestion, governance, and license verification (Rule 6)."""

import csv
import os
from pathlib import Path
import stat
import pytest
from src.data.ingest import (
    add_source_to_register,
    compute_file_sha256,
    make_immutable,
    validate_license,
    verify_source_register,
)


def test_rejection_of_unlicensed_sources():
    """Verify Rule 6: Ingestion strictly rejects sources with empty or unknown licenses."""
    invalid_licenses = ["", "   ", "unknown", "UNKNOWN", "none", "None", "unlicensed", "tbd", "n/a", None]
    for bad_lic in invalid_licenses:
        with pytest.raises(ValueError) as excinfo:
            validate_license(bad_lic)
        assert "Refusing to add source" in str(excinfo.value)


def test_add_source_reproducing_processed_record(tmp_path):
    """Test adding a new source, verifying its registered fields, and reproducing its hash."""
    test_raw_dir = tmp_path / "raw"
    test_csv = tmp_path / "manifests" / "source_register.csv"

    # Create local sample file
    sample_src = tmp_path / "pca_derivation.md"
    content = "# Principal Component Analysis\nDerivation of first principal component by maximizing variance."
    sample_src.write_text(content, encoding="utf-8")

    record = add_source_to_register(
        source_id="SRC-TEST-001",
        title="PCA Variance Derivation",
        publisher_or_author="Prof. Alan Turing",
        source_url="local://sample/pca.md",
        license_type="CC-BY-4.0",
        allowed_use="Pretraining Domain ML",
        domain_topic="Linear Algebra & PCA",
        language="en",
        notes="Undergraduate exam derivation note",
        local_file_path=sample_src,
        register_csv=test_csv,
        raw_dir=test_raw_dir,
    )

    # 1. Verify returned record matches file
    assert record["source_id"] == "SRC-TEST-001"
    assert record["license"] == "CC-BY-4.0"
    assert record["status"] == "ingested"

    # 2. Verify destination file exists in raw_dir
    dest_file = test_raw_dir / "SRC-TEST-001_pca.md"
    assert dest_file.exists()
    computed_hash = compute_file_sha256(dest_file)
    assert record["file_hash"] == computed_hash
    assert int(record["raw_size"]) == dest_file.stat().st_size

    # 3. Verify record was written to source_register.csv
    assert test_csv.exists()
    with open(test_csv, "r", encoding="utf-8") as f:
        reader = list(csv.DictReader(f))
        assert len(reader) == 1
        saved = reader[0]
        assert saved["source_id"] == "SRC-TEST-001"
        assert saved["file_hash"] == computed_hash
        assert saved["license"] == "CC-BY-4.0"


def test_hash_verification_and_tampering_detection(tmp_path):
    """Test verification pass catches intact files and reports tampered files."""
    test_raw_dir = tmp_path / "raw"
    test_csv = tmp_path / "manifests" / "source_register.csv"

    sample_src = tmp_path / "backprop.txt"
    sample_src.write_text("Backpropagation chain rule equations", encoding="utf-8")

    add_source_to_register(
        source_id="SRC-TEST-002",
        title="Backpropagation Notes",
        publisher_or_author="ML Lab",
        source_url="local://sample/backprop.txt",
        license_type="Apache-2.0",
        allowed_use="Pretraining",
        domain_topic="Neural Networks",
        local_file_path=sample_src,
        register_csv=test_csv,
        raw_dir=test_raw_dir,
    )

    # Audit pass should succeed on untampered file
    res = verify_source_register(register_csv=test_csv, raw_dir=test_raw_dir)
    assert res["status"] == "OK"
    assert res["verified"] == 1
    assert len(res["mismatches"]) == 0

    # Simulate unauthorized tampering
    dest_file = test_raw_dir / "SRC-TEST-002_backprop.txt"
    # Temporarily restore write permission to simulate corruption
    os.chmod(dest_file, stat.S_IWRITE | stat.S_IREAD)
    with open(dest_file, "a", encoding="utf-8") as f:
        f.write("\nCorrupted line injected!")
    make_immutable(dest_file)

    # Audit pass should detect the tampering
    res_tampered = verify_source_register(register_csv=test_csv, raw_dir=test_raw_dir)
    assert res_tampered["status"] == "FAILED"
    assert len(res_tampered["mismatches"]) == 1
    assert res_tampered["mismatches"][0]["source_id"] == "SRC-TEST-002"


def test_raw_data_immutability(tmp_path):
    """Test that make_immutable removes write permissions."""
    test_file = tmp_path / "immutable.txt"
    test_file.write_text("Immutable content", encoding="utf-8")

    make_immutable(test_file)
    # Check that write permission is removed
    mode = test_file.stat().st_mode
    # On Windows stat.S_IWRITE is cleared
    assert not (mode & stat.S_IWUSR)

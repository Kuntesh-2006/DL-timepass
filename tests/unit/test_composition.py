"""Unit tests for pretraining token composition auditing and strict hash-backed counting."""

from pathlib import Path
from src.data.composition import audit_corpus_composition, format_composition_report
from src.data.ingest import compute_file_sha256


def test_composition_audit_report(tmp_path):
    """Test composition audit runs and generates markdown report."""
    csv_path = tmp_path / "source_register.csv"
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()

    # Create dummy source register
    csv_content = (
        "source_id,title,publisher_or_author,source_url,access_date,license,allowed_use,domain_topic,language,file_hash,raw_size,status,reviewer,notes\n"
        "SRC-GEN-01,WikiText,Salesforce,url,2026-11-19,CC-BY-SA-3.0,Pretraining,General English,en,hash1,420000,declared,Reviewer,general anchor\n"
        "SRC-DOM-01,ML Notes,Uni,url,2026-11-19,CC-BY-4.0,Pretraining,Machine Learning Core,en,hash2,600000,declared,Reviewer,domain textbook\n"
        "SRC-COD-01,NumPy Code,OSS,url,2026-11-19,MIT,Pretraining,Python Implementation,en,hash3,150000,declared,Reviewer,code and formula\n"
    )
    csv_path.write_text(csv_content, encoding="utf-8")

    audit = audit_corpus_composition(register_csv=csv_path, raw_dir=raw_dir)
    # Since raw_dir has no files matching hash1/hash2/hash3, ingested tokens MUST be 0!
    assert audit["total_ingested_tokens"] == 0
    assert audit["total_planned_tokens"] > 0
    assert audit["percentages"]["planned"]["general"] > 0
    assert audit["percentages"]["planned"]["domain"] > 0

    report = format_composition_report(audit)
    assert "Pretraining Token Composition Report" in report
    assert "General" in report
    assert "Domain" in report


def test_only_existing_hash_matched_files_count_in_ingested(tmp_path):
    """Rule 1: Verify tokens count as ingested ONLY if file exists with matching hash."""
    csv_path = tmp_path / "source_register.csv"
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()

    # 1. Create a physical raw file for domain ML
    domain_file = raw_dir / "SRC-DOM-01_notes.txt"
    domain_file.write_text("Supervised learning optimization loss gradient " * 100, encoding="utf-8")
    real_hash = compute_file_sha256(domain_file)
    real_size = domain_file.stat().st_size

    # 2. Register: SRC-DOM-01 with real hash, SRC-GEN-01 as declared (not on disk)
    csv_content = (
        "source_id,title,publisher_or_author,source_url,access_date,license,allowed_use,domain_topic,language,file_hash,raw_size,status,reviewer,notes\n"
        f"SRC-DOM-01,Real ML Notes,Uni,local://notes,2026-11-19,CC-BY-4.0,Pretraining,Machine Learning Core,en,{real_hash},{real_size},ingested,Reviewer,verified\n"
        "SRC-GEN-01,Planned General,Org,url,2026-11-19,CC-BY-SA-3.0,Pretraining,General English,en,PENDING_HASH,500000,declared,Reviewer,subsample ~15M\n"
    )
    csv_path.write_text(csv_content, encoding="utf-8")

    audit = audit_corpus_composition(register_csv=csv_path, raw_dir=raw_dir)

    # Ingested counts ONLY the verified domain file
    assert audit["total_ingested_tokens"] > 0
    assert audit["categories"]["domain"]["ingested_tokens"] > 0
    assert audit["categories"]["domain"]["sources_ingested"] == 1

    # General stream tokens are strictly in planned, NOT in ingested!
    assert audit["categories"]["general"]["ingested_tokens"] == 0
    assert audit["categories"]["general"]["planned_tokens"] > 0
    assert audit["categories"]["general"]["sources_planned"] == 1

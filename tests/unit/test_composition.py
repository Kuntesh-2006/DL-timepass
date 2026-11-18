"""Unit tests for pretraining token composition auditing."""

from pathlib import Path
from src.data.composition import audit_corpus_composition, format_composition_report


def test_composition_audit_report(tmp_path):
    """Test composition audit runs and generates markdown report."""
    csv_path = tmp_path / "source_register.csv"
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()

    # Create dummy source register
    csv_content = (
        "source_id,title,publisher_or_author,source_url,access_date,license,allowed_use,domain_topic,language,file_hash,raw_size,status,reviewer,notes\n"
        "SRC-GEN-01,WikiText,Salesforce,url,2026-11-19,CC-BY-SA-3.0,Pretraining,General English,en,hash1,420000,ingested,Reviewer,general anchor\n"
        "SRC-DOM-01,ML Notes,Uni,url,2026-11-19,CC-BY-4.0,Pretraining,Machine Learning Core,en,hash2,600000,ingested,Reviewer,domain textbook\n"
        "SRC-COD-01,NumPy Code,OSS,url,2026-11-19,MIT,Pretraining,Python Implementation,en,hash3,150000,ingested,Reviewer,code and formula\n"
    )
    csv_path.write_text(csv_content, encoding="utf-8")

    audit = audit_corpus_composition(register_csv=csv_path, raw_dir=raw_dir)
    assert audit["total_pretraining_tokens_est"] > 0
    assert "percentages" in audit
    # Check general is around 35% (420k / 1170k ~ 35.8%)
    assert audit["percentages"]["general"] > 30.0
    # Check domain is around 51% (600k / 1170k ~ 51.2%)
    assert audit["percentages"]["domain"] >= 50.0

    report = format_composition_report(audit)
    assert "Pretraining Token Composition Report" in report
    assert "General" in report
    assert "Domain" in report

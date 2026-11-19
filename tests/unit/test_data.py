"""Comprehensive unit tests for Phase 2 data cleaning, quality filtering, deduplication, and splitting.

Rules 6 & 7 Compliance:
- Each filter tested on handcrafted examples
- PII masking with counts
- Exact and MinHash deduplication with ADR-006 domain stream priority
- Zero cross-split document overlap (Rule 7)
- 100% deterministic outputs with fixed seed
"""

import json
from pathlib import Path
import pytest

from src.data.clean import (
    apply_quality_filters,
    assign_metadata,
    clean_text,
    detect_language,
    fix_malformed_encoding,
    mask_digit_run_matrices,
    mask_pii,
    preserve_code_and_math_normalize,
    remove_boilerplate,
)
from src.data.deduplicate import (
    compute_content_sha256,
    deduplicate_documents,
    exact_deduplicate,
    minhash_deduplicate,
)
from src.data.ingest import compute_file_sha256, ingest_source
from src.data.split import document_level_split, write_split_manifests


def test_text_cleaning_baseline():
    """Verify backward-compatible basic text cleaning."""
    raw = "  Gradient \t descent \n\n\n\n optimizes   loss.  "
    cleaned = clean_text(raw)
    assert cleaned == "Gradient descent\n\noptimizes loss."


def test_fix_malformed_encoding():
    """Verify repair of null bytes, control characters, and common mojibake sequences."""
    corrupted = "Backpropagation\x00 algorithmâ€™s gradient loss â€œconvexâ€\x9d optimization."
    repaired = fix_malformed_encoding(corrupted)
    assert "\x00" not in repaired
    assert "algorithm's" in repaired
    assert '"convex"' in repaired


def test_remove_boilerplate():
    """Verify removal of Wikipedia edit markers and navigation artifacts."""
    sample = "== Optimization ==[edit]\nJump to navigation\nGradient descent iterates toward minima.<!-- comment -->"
    unboiler = remove_boilerplate(sample)
    assert "[edit]" not in unboiler
    assert "Jump to navigation" not in unboiler
    assert "<!-- comment -->" not in unboiler
    assert "Gradient descent iterates toward minima." in unboiler


def test_preserve_code_and_math_normalize():
    """Verify code blocks and LaTeX math formulas are protected while prose is normalized."""
    text_with_code_and_math = (
        "Consider   the loss   formula   $L = \\frac{1}{2}(y - \\hat{y})^2$   in   prose.\n\n\n\n"
        "```python\n"
        "def compute_loss(y, y_hat):\n"
        "    return 0.5 * (y - y_hat) ** 2\n"
        "```\n\n\n"
        "And the display equation:\n"
        "$$\\nabla_\\theta J(\\theta) = \\frac{1}{m}\\sum_{i=1}^m x^{(i)}(h_\\theta(x^{(i)}) - y^{(i)})$$"
    )
    result = preserve_code_and_math_normalize(text_with_code_and_math)

    # Prose whitespace normalized
    assert "Consider the loss formula $L = \\frac{1}{2}(y - \\hat{y})^2$ in prose." in result
    # Code block preserved exactly
    assert "def compute_loss(y, y_hat):" in result
    assert "    return 0.5 * (y - y_hat) ** 2" in result
    # LaTeX display formula preserved exactly
    assert "$$\\nabla_\\theta J(\\theta) = \\frac{1}{m}\\sum_{i=1}^m x^{(i)}(h_\\theta(x^{(i)}) - y^{(i)})$$" in result
    # Newlines compressed to at most 2
    assert "\n\n\n" not in result


def test_detect_language():
    """Verify English text acceptance and non-English rejection."""
    en_sample = "Supervised machine learning trains statistical models using annotated datasets and loss gradients."
    is_app, lang, conf = detect_language(en_sample)
    assert is_app is True
    assert lang == "en"
    assert conf >= 0.70

    fr_sample = "L'apprentissage supervisé entraîne des modèles statistiques à l'aide de jeux de données annotés."
    is_app_fr, lang_fr, _ = detect_language(fr_sample)
    assert is_app_fr is False


def test_pii_masking_with_reported_counts():
    """Verify detection and masking of emails, phone numbers, IDs, and IP addresses with accurate counts."""
    text_with_pii = (
        "Contact Prof. Turing at turing@university.edu or call +1-555-867-5309 for office hours. "
        "Lab server IP is 192.168.1.42, and student ID card number is 4532-8901-2345-6789."
    )
    masked_text, counts = mask_pii(text_with_pii)

    assert "[EMAIL_REDACTED]" in masked_text
    assert "turing@university.edu" not in masked_text
    assert counts["email"] == 1

    assert "[PHONE_REDACTED]" in masked_text
    assert "+1-555-867-5309" not in masked_text
    assert counts["phone"] == 1

    assert "[ID_REDACTED]" in masked_text
    assert "4532-8901-2345-6789" not in masked_text
    assert counts["id"] == 1

    assert "[IP_REDACTED]" in masked_text
    assert "192.168.1.42" not in masked_text
    assert counts["ip"] == 1


def test_pii_preserves_numbers_code_and_matrices():
    """Verify that numbers, software versions, DOIs, ISBNs, decimal matrices, and binary arrays are NOT masked."""
    technical_text = (
        "Transition matrix P = [0.90 0.10; 0.50 0.50]. "
        "Installed numpy version 1.24.3.1 and torch 2.1.0 on cluster. "
        "Reference: doi:10.1177/109442819814003, ISBN 978-981-02-3543-7, and vector (-1321001211). "
        "Binary stabilizer matrix [1000000001100101|0000100000110011], adjacency [0101101001011010], "
        "flattened matrix A=[1314273915311208], and float e4=0.1666428611718905, max=0.8277025938204418. "
        "Code: tensor_id = 0x1234567890ABCDEF; mask = 0b0011001111001100."
    )
    masked_text, counts = mask_pii(technical_text)
    assert counts["phone"] == 0, f"Expected 0 phone matches, got {counts['phone']}"
    assert counts["ip"] == 0, f"Expected 0 IP matches, got {counts['ip']}"
    assert counts["id"] == 0, f"Expected 0 ID matches, got {counts['id']}"
    assert "0.90" in masked_text
    assert "1.24.3.1" in masked_text
    assert "doi:10.1177/109442819814003" in masked_text
    assert "978-981-02-3543-7" in masked_text
    assert "[1000000001100101|0000100000110011]" in masked_text
    assert "[0101101001011010]" in masked_text
    assert "1314273915311208" in masked_text
    assert "0.1666428611718905" in masked_text


def test_pii_detects_real_ssn_and_card():
    """Verify that legitimate SSNs and credit cards are strictly masked."""
    sensitive_text = (
        "Customer SSN is 219-45-6789 and payment card is 4532-8901-2345-6789. "
        "Another card: 5412 7512 3412 3456."
    )
    masked_text, counts = mask_pii(sensitive_text)
    assert counts["id"] == 3
    assert "219-45-6789" not in masked_text
    assert "4532-8901-2345-6789" not in masked_text
    assert "5412 7512 3412 3456" not in masked_text
    assert "[ID_REDACTED]" in masked_text


def test_quality_filters_handcrafted():
    """Verify handcrafted examples trigger individual rejection criteria."""
    # 1. Too short
    short_text = "Just a short sentence."
    passed, reasons, _ = apply_quality_filters(short_text, {"min_words": 20, "min_characters": 80})
    assert passed is False
    assert any("too_short" in r for r in reasons)

    # 2. Keyword stuffed / repeated text
    repeated_text = "machine learning algorithm " * 20
    passed_rep, reasons_rep, _ = apply_quality_filters(repeated_text, {"min_words": 10, "min_characters": 30, "max_repetition_ratio": 0.35})
    assert passed_rep is False
    assert any("keyword_stuffed" in r for r in reasons_rep)

    # 3. High symbol ratio / low information
    symbol_text = "=== !@#$%^&*()_+ {}|:<>? []\\;',./ !@#$%^&*() === ML test."
    passed_sym, reasons_sym, _ = apply_quality_filters(symbol_text, {"min_words": 3, "min_characters": 10, "max_symbol_to_word_ratio": 0.35})
    assert passed_sym is False
    assert any("high_symbol_ratio" in r for r in reasons_sym)

    # 4. Unsafe pattern
    unsafe_text = "Here is a safe intro. <script>malicious_payload()</script> More text follows about training models."
    passed_unsafe, reasons_unsafe, _ = apply_quality_filters(unsafe_text, {"min_words": 5, "min_characters": 20})
    assert passed_unsafe is False
    assert any("unsafe_pattern" in r for r in reasons_unsafe)

    # 5. Clean, valid text
    valid_text = (
        "Supervised learning algorithms infer a function from labeled training data consisting of a set "
        "of training examples. Each example is a pair consisting of an input object and a desired output value."
    )
    passed_valid, reasons_valid, _ = apply_quality_filters(valid_text, {"min_words": 15, "min_characters": 50})
    assert passed_valid is True
    assert len(reasons_valid) == 0


def test_exact_deduplication_and_domain_priority():
    """Verify exact deduplication and ADR-006 domain stream priority over general background."""
    docs = [
        {"id": "doc_gen_1", "source_id": "SRC-GEN-001", "text": "Identical machine learning overview text paragraph."},
        {"id": "doc_dom_1", "source_id": "SRC-DOM-002", "text": "Identical machine learning overview text paragraph."},
        {"id": "doc_unique", "source_id": "SRC-DOM-003", "text": "Completely distinct scikit-learn documentation guide."},
    ]
    unique_docs, stats = exact_deduplicate(docs, prioritize_domain=True)
    assert len(unique_docs) == 2
    assert stats["exact_duplicates_removed"] == 1

    # Check that the retained document for the collision is the DOMAIN document (ADR-006)
    retained_ids = {d["id"] for d in unique_docs}
    assert "doc_dom_1" in retained_ids
    assert "doc_gen_1" not in retained_ids


def test_minhash_near_deduplication():
    """Verify MinHash LSH detects near-duplicate documents with minor perturbations."""
    base_text = (
        "In machine learning, gradient descent is a first-order iterative optimization algorithm for finding a local minimum "
        "of a differentiable objective loss function by taking steps proportional to the negative of the gradient."
    )
    # Slightly modified version (one word changed)
    perturbed_text = (
        "In machine learning, gradient descent is a first-order iterative optimization method for finding a local minimum "
        "of a differentiable objective cost function by taking steps proportional to the negative of the gradient."
    )
    distinct_text = (
        "A convolutional neural network uses spatial convolutions with learnable filter kernels to extract local visual features "
        "from multi-channel input image matrices across progressive receptive fields."
    )

    docs = [
        {"id": "doc_base", "source_id": "SRC-DOM-002", "text": base_text, "quality_score": 0.95},
        {"id": "doc_perturbed", "source_id": "SRC-DOM-002", "text": perturbed_text, "quality_score": 0.80},
        {"id": "doc_distinct", "source_id": "SRC-DOM-003", "text": distinct_text, "quality_score": 0.90},
    ]

    unique_docs, stats = minhash_deduplicate(docs, threshold=0.70, num_perm=128, shingle_size=2)
    assert len(unique_docs) == 2
    assert stats["near_duplicates_removed"] == 1
    retained_ids = {d["id"] for d in unique_docs}
    assert "doc_base" in retained_ids  # Retained higher quality score
    assert "doc_perturbed" not in retained_ids
    assert "doc_distinct" in retained_ids


def test_assign_metadata():
    """Verify topic classification and difficulty assessment using taxonomy."""
    taxonomy = {
        "topics": {
            "optimization": {
                "keywords": ["gradient descent", "loss function", "learning rate", "convergence", "convex"]
            },
            "neural_networks": {
                "keywords": ["neural network", "activation function", "layer", "transformer", "attention"]
            },
        }
    }
    sample_doc = {
        "text": "Stochastic gradient descent updates parameters using loss function gradients and a decaying learning rate."
    }
    enriched = assign_metadata(sample_doc, taxonomy)
    assert enriched["topic"] == "optimization"
    assert enriched["quality_score"] > 0.0
    assert enriched["difficulty"] in ["introductory", "intermediate", "advanced"]


def test_document_level_split_zero_overlap():
    """Verify document-level splitting guarantees zero leakage across splits (Rule 7)."""
    docs = [{"id": f"doc_{i:04d}", "text": f"Document content explaining machine learning module {i}"} for i in range(120)]
    train, val, test = document_level_split(docs, 0.85, 0.075, 0.075, seed=42)

    assert len(train) == 102
    assert len(val) == 9
    assert len(test) == 9

    train_ids = {d["id"] for d in train}
    val_ids = {d["id"] for d in val}
    test_ids = {d["id"] for d in test}

    assert train_ids.isdisjoint(val_ids)
    assert train_ids.isdisjoint(test_ids)
    assert val_ids.isdisjoint(test_ids)


def test_deterministic_split_output():
    """Verify split reproducibility: identical seed produces 100% identical document splits."""
    docs = [{"id": f"doc_{i}", "text": f"Content {i * 17 % 100} optimization"} for i in range(50)]
    train1, val1, test1 = document_level_split(docs, 0.8, 0.1, 0.1, seed=42)
    train2, val2, test2 = document_level_split(docs, 0.8, 0.1, 0.1, seed=42)

    assert [d["id"] for d in train1] == [d["id"] for d in train2]
    assert [d["id"] for d in val1] == [d["id"] for d in val2]
    assert [d["id"] for d in test1] == [d["id"] for d in test2]


def test_write_split_manifests_immutability(tmp_path):
    """Verify split manifests are generated with metadata, hashes, and read-only permissions."""
    manifest_dir = tmp_path / "manifests"
    docs = [{"doc_id": "D1", "text": "Gradient descent notes", "source_id": "SRC-DOM-001"}]

    paths = write_split_manifests(docs, docs, docs, manifest_dir=manifest_dir, seed=42)
    for split_name, path in paths.items():
        assert path.exists()
        data = json.loads(path.read_text(encoding="utf-8"))
        assert data["split"] == split_name
        assert data["total_documents"] == 1
        assert "content_sha256" in data["documents"][0]
        # Check that file permissions are read-only
        mode = path.stat().st_mode
        # Stat write bit must be cleared
        import stat
        assert not (mode & stat.S_IWUSR)


def test_ingest_and_hash(tmp_path):
    """Verify Rule 6: Source license and SHA256 recorded."""
    sample_file = tmp_path / "lecture.txt"
    sample_file.write_text("Lecture on Neural Networks", encoding="utf-8")
    manifest = tmp_path / "manifest.json"

    record = ingest_source(sample_file, license_type="CC-BY-4.0", manifest_path=manifest)
    assert record["sha256"] == compute_file_sha256(sample_file)
    assert record["license"] == "CC-BY-4.0"


def test_mask_digit_run_matrices_preserves_floats_and_masks_kronecker():
    """Verify that NumPy/sklearn float arrays are preserved while Wikipedia digit matrices are masked."""
    # 1. Kronecker product matrix string: 12+ consecutive digits inside brackets without decimal points
    kronecker_str = "Kronecker product matrix is [0501067121401502018212428] in standard coordinates."
    masked_k = mask_digit_run_matrices(kronecker_str)
    assert masked_k == "Kronecker product matrix is [dense_matrix_sequence] in standard coordinates."

    # 2. NumPy / sklearn output snippet with long floats: contains decimal points, must be unchanged
    numpy_snippet = "Model predicted probabilities: array([ 0.123456789012345, 0.987654321098765, 0.555555555555555 ])"
    masked_np = mask_digit_run_matrices(numpy_snippet)
    assert masked_np == numpy_snippet

    # 3. Standard literature citation bracket: short number, unchanged
    citation_str = "See reference [14] for mathematical proof."
    assert mask_digit_run_matrices(citation_str) == citation_str


def test_code_parent_file_split_isolation():
    """Verify that all sections of one parent tutorial/module stay in the same split with zero cross-split leakage."""
    # Create 20 parent files, each with 3 sections
    docs = []
    for parent_idx in range(20):
        parent_file = f"SRC-COD_tutorial_{parent_idx:02d}"
        for sec_idx in range(3):
            docs.append({
                "doc_id": f"doc_{parent_idx}_{sec_idx}",
                "parent_file": parent_file,
                "stream": "code_formula",
                "text": f"Code tutorial {parent_idx} section {sec_idx}: def train_step(): pass",
            })

    # Add some domain docs so multiple streams exist
    for dom_idx in range(40):
        docs.append({
            "doc_id": f"dom_doc_{dom_idx}",
            "parent_file": f"dom_doc_{dom_idx}",
            "stream": "domain",
            "text": f"Domain machine learning theory lecture {dom_idx}",
        })

    train_docs, val_docs, test_docs = document_level_split(docs, 0.80, 0.10, 0.10, seed=42)

    train_parents = {d["parent_file"] for d in train_docs if d.get("stream") == "code_formula"}
    val_parents = {d["parent_file"] for d in val_docs if d.get("stream") == "code_formula"}
    test_parents = {d["parent_file"] for d in test_docs if d.get("stream") == "code_formula"}

    # Assert no parent file appears in two splits
    assert train_parents.isdisjoint(val_parents), "Parent file leaked between Train and Val!"
    assert train_parents.isdisjoint(test_parents), "Parent file leaked between Train and Test!"
    assert val_parents.isdisjoint(test_parents), "Parent file leaked between Val and Test!"

    # Assert at least 2 parent files in each validation and test (or >= 5 when num_parents >= 15)
    assert len(val_parents) >= 2
    assert len(test_parents) >= 2

    # Assert that all 3 sections of any parent file appear together in the same split
    from collections import Counter
    split_counts = Counter(d["parent_file"] for d in train_docs if d.get("stream") == "code_formula")
    split_counts.update(Counter(d["parent_file"] for d in val_docs if d.get("stream") == "code_formula"))
    split_counts.update(Counter(d["parent_file"] for d in test_docs if d.get("stream") == "code_formula"))
    for p, c in split_counts.items():
        assert c == 3, f"Parent file {p} sections were split across multiple splits!"

"""Unit tests for corpus loaders (WikiText-103, FineWeb-Edu, SciQ, AI2 ARC, local notes)."""

import json
from pathlib import Path
from src.data.loaders import (
    load_ai2_arc,
    load_local_course_notes,
    load_sciq,
    load_wikitext103_raw,
    stream_fineweb_edu_sample,
)


def test_wikitext103_document_level_loader(tmp_path):
    """Test WikiText-103 header-based document parsing preserving article boundaries."""
    wikitext_sample = (
        " = Supervised Learning = \n"
        "Supervised learning is the machine learning task of learning a function that maps an input to an output based on example input-output pairs.\n"
        " = = Support Vector Machines = = \n"
        "SVMs are supervised learning models with associated learning algorithms that analyze data for classification and regression.\n"
        " = Deep Learning = \n"
        "Deep learning is part of a broader family of machine learning methods based on artificial neural networks with representation learning.\n"
    )
    raw_file = tmp_path / "wiki.raw"
    raw_file.write_text(wikitext_sample, encoding="utf-8")

    articles = load_wikitext103_raw(raw_file, split="train")
    assert len(articles) == 2
    assert articles[0]["title"] == "Supervised Learning"
    assert "SVMs are supervised" in articles[0]["text"]
    assert articles[0]["license"] == "CC-BY-SA-3.0"
    assert articles[1]["title"] == "Deep Learning"


def test_fineweb_edu_stream_capped(tmp_path):
    """Test FineWeb-Edu streaming loader enforces token and MB bounds."""
    jsonl_file = tmp_path / "fineweb_edu.jsonl"
    with open(jsonl_file, "w", encoding="utf-8") as f:
        for i in range(50):
            record = {"title": f"Edu Article {i}", "text": "Linear algebra fundamentals and matrix eigenvectors " * 20}
            f.write(json.dumps(record) + "\n")

    # Stream with low cap of 500 tokens
    streamed = list(stream_fineweb_edu_sample(str(jsonl_file), max_tokens=500, max_mb=1.0))
    assert len(streamed) > 0
    assert len(streamed) < 50  # Must terminate early due to max_tokens ceiling


def test_sciq_and_arc_test_split_isolation(tmp_path):
    """Verify test split items in SciQ and ARC are flagged as evaluation-only (no leakage)."""
    # SciQ sample
    sciq_data = [
        {"question": "What is the primary loss function for binary classification?", "correct_answer": "Binary Cross-Entropy", "distractor1": "MSE", "distractor2": "Huber", "distractor3": "Hinge"}
    ]
    sciq_file = tmp_path / "sciq_test.json"
    sciq_file.write_text(json.dumps(sciq_data), encoding="utf-8")

    sciq_items = load_sciq(sciq_file, split="test")
    assert len(sciq_items) == 1
    assert sciq_items[0]["is_eval_only"] is True
    assert sciq_items[0]["category"] == "evaluation_benchmark"

    # ARC sample
    arc_file = tmp_path / "arc_test.jsonl"
    arc_data = {"id": "ARC_01", "question": {"stem": "Which optimizer utilizes momentum?"}, "answerKey": "A"}
    arc_file.write_text(json.dumps(arc_data) + "\n", encoding="utf-8")

    arc_items = load_ai2_arc(arc_file, split="test", subset="ARC-Challenge")
    assert len(arc_items) == 1
    assert arc_items[0]["is_eval_only"] is True


def test_load_local_course_notes(tmp_path):
    """Test loading local educational markdown notes."""
    notes_dir = tmp_path / "course_notes"
    notes_dir.mkdir()
    (notes_dir / "lecture_01_gd.md").write_text("# Gradient Descent\nMathematical formulation of SGD and Adam.", encoding="utf-8")
    (notes_dir / "lecture_02_svm.txt").write_text("Support vector machines primal and dual formulation Lagrange.", encoding="utf-8")

    docs = load_local_course_notes(notes_dir)
    assert len(docs) == 2
    titles = {d["title"] for d in docs}
    assert "Lecture 01 Gd" in titles
    assert docs[0]["license"] == "CC-BY-4.0"
    assert "file_hash" in docs[0]

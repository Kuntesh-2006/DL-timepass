---
annotations_creators:
- machine-derived
- expert-curated
language_creators:
- found
language:
- en
license:
- cc-by-sa-3.0
- bsd-3-clause
- cc0-1.0
multilinguality:
- monolingual
size_categories:
- 1K<n<10K
source_datasets:
- wikitext-103
- wikipedia
- scikit-learn
- pytorch-tutorials
- arxiv-abstracts
task_categories:
- text-generation
- question-answering
task_ids:
- language-modeling
pretty_name: Machine Learning Educational Pretraining Corpus (Standard Band)
---

# Dataset Card for Domain-LLM ML Educational Assistant Corpus

## Table of Contents
- [Dataset Description](#dataset-description)
- [Dataset Structure](#dataset-structure)
- [Dataset Governance & Provenance](#dataset-governance--provenance)
- [Preprocessing Pipeline](#preprocessing-pipeline)
- [Data Splits](#data-splits)
- [Ethical Considerations & Limitations](#ethical-considerations--limitations)

## Dataset Description
- **Curated By:** Senior ML Engineering Team (TY BTech Major Project)
- **Language:** English (`en`)
- **Domain:** Undergraduate Machine Learning, Deep Learning, and Mathematical Optimization
- **Token Target:** Standard Band (30M–80M Clean Pretraining Tokens; Current Active Slice: 8,280,605 tokens across 2,981 documents)

## Dataset Structure

### Data Instances
Each instance in the processed JSONL manifests represents an atomic, document-level educational unit:
```json
{
  "doc_id": "SRC-DOM-002_000001",
  "source_id": "SRC-DOM-002",
  "title": "Machine learning",
  "stream": "domain",
  "topic": "supervised_learning",
  "difficulty": "intermediate",
  "quality_score": 0.8421,
  "license": "CC-BY-SA-3.0",
  "content_sha256": "3a4b5c...",
  "char_count": 25410,
  "word_count": 3840,
  "approx_tokens": 6050,
  "text": "... cleaned document prose ..."
}
```

### Splits and Token Budget
Partitioned at the document boundary **before** chunking and tokenization (Rule 7):
- **Train Split:** `2,533` documents | `7,070,494` tokens (85.0%)
- **Validation Split:** `223` documents | `603,047` tokens (7.5%)
- **Test Split:** `225` documents | `607,064` tokens (7.5%)

## Dataset Governance & Provenance
Every raw component has verified legal provenance tracked in `data/manifests/source_register.csv`:
1. **WikiText-103 Subsample (`SRC-GEN-001`):** CC-BY-SA-3.0 (General anchor)
2. **Wikipedia ML Category Articles (`SRC-DOM-002`):** CC-BY-SA-3.0 (Domain core)
3. **Scikit-Learn User Guide (`SRC-DOM-003`):** BSD-3-Clause (Domain algorithms & APIs)
4. **arXiv cs.LG & stat.ML Abstracts (`SRC-DOM-004`):** CC0-1.0 Public Domain (Recent ML literature)
5. **PyTorch & NumPy Pedagogical Docs (`SRC-COD-001`):** BSD-3-Clause (Code & mathematical formulation)

## Preprocessing Pipeline
1. **Encoding & Boilerplate:** Mojibake repaired; edit tags and navigation strings excised.
2. **Unicode & Formatting:** NFKC normalized while protecting fenced code blocks and LaTeX expressions.
3. **Language Detection:** Restricted strictly to English (`en`).
4. **Deduplication:** Exact SHA-256 and MinHash LSH ($s \ge 0.85$). ADR-006 domain prioritization applied.
5. **Quality Filtering:** Bounded by minimum length, repetition entropy, symbol ratio, and domain relevance.
6. **Privacy:** Masked all emails (`1`), phones (`581`), IDs (`10`), and IPs (`55`).

## Ethical Considerations & Limitations
- **Evaluation Benchmark Isolation:** Evaluation benchmarks (`SciQ`, `AI2 ARC`) are isolated in `data/eval/` and verified to possess **zero** document or token overlap with the pretraining corpus.
- **Academic Scope:** The corpus is specifically balanced for undergraduate engineering education. It should not be used as an unrestricted clinical or general-domain language model without additional fine-tuning.

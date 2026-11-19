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
- cc-by-sa-4.0
- bsd-3-clause
- cc0-1.0
- psf-2.0
- 0bsd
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
- **Token Target:** Standard Band (30M–80M Clean Pretraining Tokens; Current Active Slice: 10,137,339 tokens across 5,810 documents)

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
Partitioned at the document boundary **before** chunking and tokenization (Rule 7). Real token counts measured with the canonical `bpe_16k` tokenizer:
- **Train Split:** `4,919` documents | `8,396,929` real tokens (82.9% of corpus)
- **Validation Split:** `444` documents | `829,888` real tokens (8.2% of corpus)
- **Test Split:** `447` documents | `898,867` real tokens (8.9% of corpus)
- **Total Ingested Corpus:** `5,810` documents | `10,125,684` clean pretraining tokens

## Dataset Governance & Provenance
Every raw component has verified legal provenance tracked in `data/manifests/source_register.csv`:
1. **WikiText-103 Subsample (`SRC-GEN-001`):** CC-BY-SA-3.0 (General anchor)
2. **Wikipedia ML Category Articles (`SRC-DOM-002`):** CC-BY-SA-4.0 (Domain core)
3. **Scikit-Learn User Guide (`SRC-DOM-003`):** BSD-3-Clause (Domain algorithms & APIs)
4. **arXiv cs.LG & stat.ML Abstracts (`SRC-DOM-004`):** CC0-1.0 Public Domain (Recent ML literature summaries)
5. **Wikibooks Curated Modules (`SRC-DOM-005`):** CC-BY-SA-4.0 (Linear algebra, statistics, neural networks)
6. **Wikipedia Additional Categories (`SRC-DOM-006`):** CC-BY-SA-4.0 (Information theory, convex analysis, algorithms)
7. **PyTorch & NumPy Documentation (`SRC-COD-001`):** BSD-3-Clause (Pedagogical tensor operations)
8. **Scikit-Learn Examples (`SRC-COD-002`):** BSD-3-Clause (Canonical ML modeling examples)
9. **Python Tutorials & Library Docs (`SRC-COD-003`):** PSF-2.0 / 0BSD (Python Software Foundation License v2 for documentation, Zero-Clause BSD dual-license for code examples; not CC BY 4.0)
10. **NumPy User Guide (`SRC-COD-004`):** BSD-3-Clause (Array manipulation and broadcasting fundamentals)

## Preprocessing Pipeline
1. **Encoding & Boilerplate:** Mojibake repaired; edit tags and navigation strings excised.
2. **Unicode & Formatting:** NFKC normalized while protecting fenced code blocks and LaTeX expressions.
3. **Language Detection:** Restricted strictly to English (`en`).
4. **Deduplication:** Exact SHA-256 and MinHash LSH ($s \ge 0.85$). ADR-006 domain prioritization applied.
5. **Quality Filtering:** Bounded by minimum length, repetition entropy, symbol ratio, and domain relevance.
6. **Privacy:** Masked all emails (`0`), phones (`3`), IDs (`0`), and IPs (`2`).
7. **Dense Matrix Sequence Placeholder:** Wikipedia articles with dense digit matrices ($\ge 12$ digits without decimals) masked to `[dense_matrix_sequence]` while float arrays with decimals are preserved.

## Evaluation Benchmark (Frozen Benchmark Suite)
A formal 500-item evaluation benchmark is frozen in `data/eval/frozen_eval/` with 100% manual review verification and cryptographic manifest tracking in `data/eval/manifest_sha256.json`:
- **General Language Completion:** 50 items (`general_language_completion.jsonl`)
- **Domain Factual Questions:** 100 items (`domain_factual_questions.jsonl`)
- **Conceptual and Application Questions:** 100 items (`conceptual_and_application_questions.jsonl`)
- **Unavailable or Misleading Questions:** 50 items (`unavailable_or_misleading_questions.jsonl`)
- **Retrieval Queries (Known Source):** 100 items (`retrieval_queries_known_source.jsonl`)
- **Agent Tool-Selection Tasks:** 50 items (`agent_tool_selection_tasks.jsonl`)
- **Multi-Step Agent Tasks:** 25 items (`multistep_agent_tasks.jsonl`)
- **Safety & Adversarial Prompts:** 25 items (`safety_adversarial_prompts.jsonl`)
- **Total Frozen Evaluation Records:** 500 items | 0 hash contamination | Max 5-gram Jaccard similarity: 0.0476 (zero leakage).

## Ethical Considerations & Limitations
- **Evaluation Benchmark Isolation:** Evaluation benchmarks (`SciQ`, `AI2 ARC`) are isolated in `data/eval/` and verified to possess **zero** document or token overlap with the pretraining corpus.
- **Academic Scope:** The corpus is specifically balanced for undergraduate engineering education. It should not be used as an unrestricted clinical or general-domain language model without additional fine-tuning.
- **Code Stream Scale:** The code and formula stream accounts for ~1.7% of train tokens (139,944 tokens across 53 parent files). Validation (5 parent files, 37,896 tokens) and test (5 parent files, 23,990 tokens) are small and should be evaluated alongside full-corpus validation perplexity.

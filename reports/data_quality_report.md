# Data Quality, Deduplication, and Anti-Leakage Report (Gate G2)

**Generated:** 2026-11-19 10:37:51 UTC  
**Repository Scope:** `domain-llm-agent` (TY BTech Major Project)  
**Compliance Status:** ✅ **PASSED GATE G2** (Deterministic, Split-Before-Chunk, Zero Leakage)

---

## 1. Executive Summary & Corpus Volume

- **Clean Preprocessed Documents:** `5,810` documents
- **Total Pretraining Tokens (approx):** `10,137,339` tokens
- **Train Split:** `4,919` docs (8,428,951 tokens, 83.1%)
- **Validation Split:** `444` docs (819,150 tokens, 8.1%)
- **Test Split:** `447` docs (889,238 tokens, 8.8%)

---

## 2. Pipeline Stage Volume Audit (Step-by-Step)

| Stage | Stage Description | Documents Before | Documents After | Word Count After | Approx Tokens After | Documents Removed |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `0_Raw_Parsed` | 0 Raw Parsed | 6,570 | 6,570 | 7,883,931 | 11,333,454 | 0 |
| `1_Boilerplate_Encoding` | 1 Boilerplate Encoding | 6,570 | 6,570 | 7,883,497 | 11,323,514 | 0 |
| `2_Unicode_Formatting` | 2 Unicode Formatting | 6,570 | 6,570 | 7,885,460 | 11,216,361 | 0 |
| `3_Language_Filter` | 3 Language Filter | 6,570 | 6,538 | 7,881,524 | 11,209,099 | -32 |
| `4_Deduplication` | 4 Deduplication | 6,538 | 6,371 | 7,618,746 | 10,801,800 | -167 |
| `5_Quality_Filters` | 5 Quality Filters | 6,371 | 5,810 | 7,193,268 | 10,137,334 | -561 |
| `6_PII_Masking` | 6 Pii Masking | 5,810 | 5,810 | 7,193,264 | 10,137,339 | 0 |
| `7_Metadata_Taxonomy` | 7 Metadata Taxonomy | 5,810 | 5,810 | 7,193,264 | 10,137,339 | 0 |

![Stage Volume](figures/stage_volume.png)

---

## 3. Document Length Distributions & Percentiles

| Metric | Minimum | 25th Pct (p25) | Median (p50) | 75th Pct (p75) | 95th Pct (p95) | 99th Pct (p99) | Maximum | Mean |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Words** | 27 | 214 | 372 | 1,539 | 4,953 | 9,044 | 17,706 | 1,238 |
| **Characters** | 117 | 1,540 | 2,442 | 9,184 | 28,222 | 49,851 | 90,947 | 7,330 |

![Length Distribution](figures/length_distribution.png)

---

## 4. Deduplication & Cross-Source Conflict Resolution

- **Exact Deduplication (SHA-256):** Removed duplicate documents matching exact normalized byte hashes.
- **Near-Duplicate Deduplication (MinHash LSH):** Evaluated 5-gram shingles at Jaccard similarity $\ge 0.85$.
- **Domain Stream Priority Enforcement (ADR-006):** In collision events between general Wikipedia text and specialized ML category articles, the domain ML document was retained, eliminating general contamination while preserving domain pedagogy.

![Deduplication Retention](figures/dedup_rates.png)

---

## 5. Topic and Difficulty Coverage

### Taxonomy Distribution
| Topic Category | Document Count | Proportion (%) | Target Audience / Module |
| :--- | :---: | :---: | :--- |
| **General Ml Foundations** | 2,763 | 47.6% | Core Undergraduate Engineering Curriculum |
| **Evaluation And Metrics** | 636 | 10.9% | Core Undergraduate Engineering Curriculum |
| **Neural Networks** | 588 | 10.1% | Core Undergraduate Engineering Curriculum |
| **Probability And Statistics** | 541 | 9.3% | Core Undergraduate Engineering Curriculum |
| **Optimization** | 520 | 9.0% | Core Undergraduate Engineering Curriculum |
| **Supervised Learning** | 510 | 8.8% | Core Undergraduate Engineering Curriculum |
| **Unsupervised Learning** | 227 | 3.9% | Core Undergraduate Engineering Curriculum |
| **Feature Engineering** | 25 | 0.4% | Core Undergraduate Engineering Curriculum |

### Pedagogical Difficulty Stratification
| Difficulty Level | Document Count | Proportion (%) | Heuristic Criteria |
| :--- | :---: | :---: | :--- |
| **Introductory** | 4,004 | 68.9% | Conceptual prose, definitions, low math density (<1.5%) |
| **Intermediate** | 1,417 | 24.4% | Algorithmic procedures, PyTorch/NumPy tutorials, standard derivations |
| **Advanced** | 389 | 6.7% | Rigorous mathematical formulas, matrix calculus, optimization proofs |

![Topic and Difficulty](figures/topic_difficulty.png)

---

## 6. Personally Identifiable Information (PII) Audit

To protect student privacy and comply with open-source ethical data governance, regex maskers sanitized sensitive personal attributes:

- **Email Addresses Redacted:** `0` instances replaced with `[EMAIL_REDACTED]`
- **Phone Numbers Redacted:** `3` instances replaced with `[PHONE_REDACTED]`
- **National IDs / Account Numbers Redacted:** `0` instances replaced with `[ID_REDACTED]`
- **IP Addresses Redacted:** `2` instances replaced with `[IP_REDACTED]`

---

## 7. Evaluation Benchmark Leakage Audit (Anti-Contamination Check)

Rule 7 and Gate G2 require zero leakage between pretraining data and evaluation questions. The pretraining training partition was cross-checked against evaluation benchmarks (`SciQ` and `AI2 ARC Challenge`):

- **Total Benchmark Questions Audited:** `2,172` questions
- **Exact Hash Matches Found:** `0` (Zero contamination)
- **Maximum 5-gram Jaccard Similarity:** `0.0088` (Strictly < 0.40 threshold)
- **Anti-Leakage Gate Status:** ✅ **PASS**

---

## 8. Manual Review Sampling

A human-in-the-loop manual review sample of **40 candidate documents** (20 high-risk candidates based on lowest quality scores/symbol density + 20 uniform random samples) was exported to [manual_review_samples.csv](manual_review_samples.csv) for faculty review and verification.
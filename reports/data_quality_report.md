# Data Quality, Deduplication, and Anti-Leakage Report (Gate G2)

**Generated:** 2026-11-19 06:52:18 UTC  
**Repository Scope:** `domain-llm-agent` (TY BTech Major Project)  
**Compliance Status:** ✅ **PASSED GATE G2** (Deterministic, Split-Before-Chunk, Zero Leakage)

---

## 1. Executive Summary & Corpus Volume

- **Clean Preprocessed Documents:** `2,981` documents
- **Total Pretraining Tokens (approx):** `8,280,605` tokens
- **Train Split:** `2,533` docs (7,070,494 tokens, 85.4%)
- **Validation Split:** `223` docs (603,047 tokens, 7.3%)
- **Test Split:** `225` docs (607,064 tokens, 7.3%)

---

## 2. Pipeline Stage Volume Audit (Step-by-Step)

| Stage | Stage Description | Documents Before | Documents After | Word Count After | Approx Tokens After | Documents Removed |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `0_Raw_Parsed` | 0 Raw Parsed | 3,190 | 3,190 | 6,251,646 | 8,685,859 | 0 |
| `1_Boilerplate_Encoding` | 1 Boilerplate Encoding | 3,190 | 3,190 | 6,251,518 | 8,681,513 | 0 |
| `2_Unicode_Formatting` | 2 Unicode Formatting | 3,190 | 3,190 | 6,253,062 | 8,605,977 | 0 |
| `3_Language_Filter` | 3 Language Filter | 3,190 | 3,162 | 6,252,506 | 8,605,443 | -28 |
| `4_Deduplication` | 4 Deduplication | 3,162 | 3,159 | 6,245,749 | 8,596,537 | -3 |
| `5_Quality_Filters` | 5 Quality Filters | 3,159 | 2,981 | 6,039,948 | 8,280,075 | -178 |
| `6_PII_Masking` | 6 Pii Masking | 2,981 | 2,981 | 6,039,938 | 8,280,605 | 0 |
| `7_Metadata_Taxonomy` | 7 Metadata Taxonomy | 2,981 | 2,981 | 6,039,938 | 8,280,605 | 0 |

![Stage Volume](figures/stage_volume.png)

---

## 3. Document Length Distributions & Percentiles

| Metric | Minimum | 25th Pct (p25) | Median (p50) | 75th Pct (p75) | 95th Pct (p95) | 99th Pct (p99) | Maximum | Mean |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Words** | 27 | 522 | 1,266 | 2,630 | 6,731 | 10,660 | 17,706 | 2,026 |
| **Characters** | 117 | 3,341 | 7,528 | 15,219 | 37,647 | 58,903 | 90,947 | 11,668 |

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
| **General Ml Foundations** | 1,259 | 42.2% | Core Undergraduate Engineering Curriculum |
| **Evaluation And Metrics** | 450 | 15.1% | Core Undergraduate Engineering Curriculum |
| **Optimization** | 319 | 10.7% | Core Undergraduate Engineering Curriculum |
| **Probability And Statistics** | 289 | 9.7% | Core Undergraduate Engineering Curriculum |
| **Supervised Learning** | 272 | 9.1% | Core Undergraduate Engineering Curriculum |
| **Neural Networks** | 254 | 8.5% | Core Undergraduate Engineering Curriculum |
| **Unsupervised Learning** | 128 | 4.3% | Core Undergraduate Engineering Curriculum |
| **Feature Engineering** | 10 | 0.3% | Core Undergraduate Engineering Curriculum |

### Pedagogical Difficulty Stratification
| Difficulty Level | Document Count | Proportion (%) | Heuristic Criteria |
| :--- | :---: | :---: | :--- |
| **Introductory** | 2,151 | 72.2% | Conceptual prose, definitions, low math density (<1.5%) |
| **Intermediate** | 723 | 24.3% | Algorithmic procedures, PyTorch/NumPy tutorials, standard derivations |
| **Advanced** | 107 | 3.6% | Rigorous mathematical formulas, matrix calculus, optimization proofs |

![Topic and Difficulty](figures/topic_difficulty.png)

---

## 6. Personally Identifiable Information (PII) Audit

To protect student privacy and comply with open-source ethical data governance, regex maskers sanitized sensitive personal attributes:

- **Email Addresses Redacted:** `1` instances replaced with `[EMAIL_REDACTED]`
- **Phone Numbers Redacted:** `581` instances replaced with `[PHONE_REDACTED]`
- **National IDs / Account Numbers Redacted:** `10` instances replaced with `[ID_REDACTED]`
- **IP Addresses Redacted:** `55` instances replaced with `[IP_REDACTED]`

---

## 7. Evaluation Benchmark Leakage Audit (Anti-Contamination Check)

Rule 7 and Gate G2 require zero leakage between pretraining data and evaluation questions. The pretraining training partition was cross-checked against evaluation benchmarks (`SciQ` and `AI2 ARC Challenge`):

- **Total Benchmark Questions Audited:** `2,172` questions
- **Exact Hash Matches Found:** `0` (Zero contamination)
- **Maximum 5-gram Jaccard Similarity:** `0.0020` (Strictly < 0.40 threshold)
- **Anti-Leakage Gate Status:** ✅ **PASS**

---

## 8. Manual Review Sampling

A human-in-the-loop manual review sample of **40 candidate documents** (20 high-risk candidates based on lowest quality scores/symbol density + 20 uniform random samples) was exported to [manual_review_samples.csv](manual_review_samples.csv) for faculty review and verification.
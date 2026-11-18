# Data Quality, Deduplication, and Anti-Leakage Report (Gate G2)

**Generated:** 2026-11-18 20:07:39 UTC  
**Repository Scope:** `domain-llm-agent` (TY BTech Major Project)  
**Compliance Status:** ✅ **PASSED GATE G2** (Deterministic, Split-Before-Chunk, Zero Leakage)

---

## 1. Executive Summary & Corpus Volume

- **Clean Preprocessed Documents:** `744` documents
- **Total Pretraining Tokens (approx):** `2,635,331` tokens
- **Train Split:** `632` docs (2,215,084 tokens, 84.1%)
- **Validation Split:** `55` docs (225,905 tokens, 8.6%)
- **Test Split:** `57` docs (194,342 tokens, 7.4%)

---

## 2. Pipeline Stage Volume Audit (Step-by-Step)

| Stage | Stage Description | Documents Before | Documents After | Word Count After | Approx Tokens After | Documents Removed |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `0_Raw_Parsed` | 0 Raw Parsed | 954 | 954 | 2,236,240 | 2,885,752 | 0 |
| `1_Boilerplate_Encoding` | 1 Boilerplate Encoding | 954 | 954 | 2,236,207 | 2,882,367 | 0 |
| `2_Unicode_Formatting` | 2 Unicode Formatting | 954 | 954 | 2,236,208 | 2,861,636 | 0 |
| `3_Language_Filter` | 3 Language Filter | 954 | 940 | 2,236,064 | 2,861,527 | -14 |
| `4_Deduplication` | 4 Deduplication | 940 | 940 | 2,236,064 | 2,861,527 | 0 |
| `5_Quality_Filters` | 5 Quality Filters | 940 | 744 | 2,101,344 | 2,635,332 | -196 |
| `6_PII_Masking` | 6 Pii Masking | 744 | 744 | 2,101,344 | 2,635,331 | 0 |
| `7_Metadata_Taxonomy` | 7 Metadata Taxonomy | 744 | 744 | 2,101,344 | 2,635,331 | 0 |

![Stage Volume](figures/stage_volume.png)

---

## 3. Document Length Distributions & Percentiles

| Metric | Minimum | 25th Pct (p25) | Median (p50) | 75th Pct (p75) | 95th Pct (p95) | 99th Pct (p99) | Maximum | Mean |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Words** | 34 | 939 | 2,069 | 3,960 | 8,505 | 11,572 | 17,706 | 2,824 |
| **Characters** | 173 | 4,777 | 10,717 | 20,799 | 44,758 | 62,644 | 89,848 | 14,878 |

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
| **General Ml Foundations** | 349 | 46.9% | Core Undergraduate Engineering Curriculum |
| **Evaluation And Metrics** | 176 | 23.7% | Core Undergraduate Engineering Curriculum |
| **Optimization** | 69 | 9.3% | Core Undergraduate Engineering Curriculum |
| **Neural Networks** | 65 | 8.7% | Core Undergraduate Engineering Curriculum |
| **Supervised Learning** | 60 | 8.1% | Core Undergraduate Engineering Curriculum |
| **Probability And Statistics** | 15 | 2.0% | Core Undergraduate Engineering Curriculum |
| **Unsupervised Learning** | 8 | 1.1% | Core Undergraduate Engineering Curriculum |
| **Feature Engineering** | 2 | 0.3% | Core Undergraduate Engineering Curriculum |

### Pedagogical Difficulty Stratification
| Difficulty Level | Document Count | Proportion (%) | Heuristic Criteria |
| :--- | :---: | :---: | :--- |
| **Introductory** | 649 | 87.2% | Conceptual prose, definitions, low math density (<1.5%) |
| **Intermediate** | 66 | 8.9% | Algorithmic procedures, PyTorch/NumPy tutorials, standard derivations |
| **Advanced** | 29 | 3.9% | Rigorous mathematical formulas, matrix calculus, optimization proofs |

![Topic and Difficulty](figures/topic_difficulty.png)

---

## 6. Personally Identifiable Information (PII) Audit

To protect student privacy and comply with open-source ethical data governance, regex maskers sanitized sensitive personal attributes:

- **Email Addresses Redacted:** `1` instances replaced with `[EMAIL_REDACTED]`
- **Phone Numbers Redacted:** `2` instances replaced with `[PHONE_REDACTED]`
- **National IDs / Account Numbers Redacted:** `0` instances replaced with `[ID_REDACTED]`
- **IP Addresses Redacted:** `0` instances replaced with `[IP_REDACTED]`

---

## 7. Evaluation Benchmark Leakage Audit (Anti-Contamination Check)

Rule 7 and Gate G2 require zero leakage between pretraining data and evaluation questions. The pretraining training partition was cross-checked against evaluation benchmarks (`SciQ` and `AI2 ARC Challenge`):

- **Total Benchmark Questions Audited:** `2,172` questions
- **Exact Hash Matches Found:** `0` (Zero contamination)
- **Maximum 5-gram Jaccard Similarity:** `0.0010` (Strictly < 0.40 threshold)
- **Anti-Leakage Gate Status:** ✅ **PASS**

---

## 8. Manual Review Sampling

A human-in-the-loop manual review sample of **40 candidate documents** (20 high-risk candidates based on lowest quality scores/symbol density + 20 uniform random samples) was exported to [manual_review_samples.csv](manual_review_samples.csv) for faculty review and verification.
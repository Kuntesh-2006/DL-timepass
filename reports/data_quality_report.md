# Data Quality, Deduplication, and Anti-Leakage Report (Gate G2)

**Generated:** 2026-11-19 08:52:12 UTC  
**Repository Scope:** `domain-llm-agent` (TY BTech Major Project)  
**Compliance Status:** ✅ **PASSED GATE G2** (Deterministic, Split-Before-Chunk, Zero Leakage)

---

## 1. Executive Summary & Corpus Volume

- **Clean Preprocessed Documents:** `5,572` documents
- **Total Pretraining Tokens (approx):** `10,047,925` tokens
- **Train Split:** `4,736` docs (8,540,161 tokens, 85.0%)
- **Validation Split:** `417` docs (752,743 tokens, 7.5%)
- **Test Split:** `419` docs (755,021 tokens, 7.5%)

---

## 2. Pipeline Stage Volume Audit (Step-by-Step)

| Stage | Stage Description | Documents Before | Documents After | Word Count After | Approx Tokens After | Documents Removed |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `0_Raw_Parsed` | 0 Raw Parsed | 6,218 | 6,218 | 7,761,028 | 11,118,147 | 0 |
| `1_Boilerplate_Encoding` | 1 Boilerplate Encoding | 6,218 | 6,218 | 7,760,620 | 11,109,857 | 0 |
| `2_Unicode_Formatting` | 2 Unicode Formatting | 6,218 | 6,218 | 7,762,583 | 11,018,635 | 0 |
| `3_Language_Filter` | 3 Language Filter | 6,218 | 6,189 | 7,758,856 | 11,011,755 | -29 |
| `4_Deduplication` | 4 Deduplication | 6,189 | 6,045 | 7,508,463 | 10,622,910 | -144 |
| `5_Quality_Filters` | 5 Quality Filters | 6,045 | 5,572 | 7,138,069 | 10,047,961 | -473 |
| `6_PII_Masking` | 6 Pii Masking | 5,572 | 5,572 | 7,138,067 | 10,047,925 | 0 |
| `7_Metadata_Taxonomy` | 7 Metadata Taxonomy | 5,572 | 5,572 | 7,138,067 | 10,047,925 | 0 |

![Stage Volume](figures/stage_volume.png)

---

## 3. Document Length Distributions & Percentiles

| Metric | Minimum | 25th Pct (p25) | Median (p50) | 75th Pct (p75) | 95th Pct (p95) | 99th Pct (p99) | Maximum | Mean |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Words** | 27 | 219 | 414 | 1,615 | 5,101 | 9,231 | 17,706 | 1,281 |
| **Characters** | 117 | 1,573 | 2,697 | 9,510 | 28,885 | 50,785 | 90,947 | 7,575 |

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
| **General Ml Foundations** | 2,599 | 46.6% | Core Undergraduate Engineering Curriculum |
| **Evaluation And Metrics** | 628 | 11.3% | Core Undergraduate Engineering Curriculum |
| **Neural Networks** | 557 | 10.0% | Core Undergraduate Engineering Curriculum |
| **Probability And Statistics** | 538 | 9.7% | Core Undergraduate Engineering Curriculum |
| **Optimization** | 504 | 9.0% | Core Undergraduate Engineering Curriculum |
| **Supervised Learning** | 497 | 8.9% | Core Undergraduate Engineering Curriculum |
| **Unsupervised Learning** | 224 | 4.0% | Core Undergraduate Engineering Curriculum |
| **Feature Engineering** | 25 | 0.4% | Core Undergraduate Engineering Curriculum |

### Pedagogical Difficulty Stratification
| Difficulty Level | Document Count | Proportion (%) | Heuristic Criteria |
| :--- | :---: | :---: | :--- |
| **Introductory** | 3,973 | 71.3% | Conceptual prose, definitions, low math density (<1.5%) |
| **Intermediate** | 1,297 | 23.3% | Algorithmic procedures, PyTorch/NumPy tutorials, standard derivations |
| **Advanced** | 302 | 5.4% | Rigorous mathematical formulas, matrix calculus, optimization proofs |

![Topic and Difficulty](figures/topic_difficulty.png)

---

## 6. Personally Identifiable Information (PII) Audit

To protect student privacy and comply with open-source ethical data governance, regex maskers sanitized sensitive personal attributes:

- **Email Addresses Redacted:** `0` instances replaced with `[EMAIL_REDACTED]`
- **Phone Numbers Redacted:** `2` instances replaced with `[PHONE_REDACTED]`
- **National IDs / Account Numbers Redacted:** `73` instances replaced with `[ID_REDACTED]`
- **IP Addresses Redacted:** `2` instances replaced with `[IP_REDACTED]`

---

## 7. Evaluation Benchmark Leakage Audit (Anti-Contamination Check)

Rule 7 and Gate G2 require zero leakage between pretraining data and evaluation questions. The pretraining training partition was cross-checked against evaluation benchmarks (`SciQ` and `AI2 ARC Challenge`):

- **Total Benchmark Questions Audited:** `2,172` questions
- **Exact Hash Matches Found:** `0` (Zero contamination)
- **Maximum 5-gram Jaccard Similarity:** `0.0029` (Strictly < 0.40 threshold)
- **Anti-Leakage Gate Status:** ✅ **PASS**

---

## 8. Manual Review Sampling

A human-in-the-loop manual review sample of **40 candidate documents** (20 high-risk candidates based on lowest quality scores/symbol density + 20 uniform random samples) was exported to [manual_review_samples.csv](manual_review_samples.csv) for faculty review and verification.
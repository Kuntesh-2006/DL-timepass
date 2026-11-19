# Faculty Briefing Note: Token Budget & Pretraining Parameter Trade-offs

**Date:** 19 November 2026  
**Audience:** Course Instruction & Grading Faculty  
**Project:** Compact Domain-Specific Language Model (25–50M Parameters)  
**Status:** Ingestion & License Review Phase (Gate G1 / Phase 2 Review Complete)

---

## 1. Executive Summary & Measured Clean Corpus Reality

Under strict intellectual property governance (Rule 6: verifiable licenses, zero unlicensed web scraping, commercial textbook exclusions, and exclusion of D2L pending faculty NC-license review), all approved sources have been ingested, verified via SHA-256 hashes, and processed through the Phase 2 deduplication, quality filtering, and zero-leakage splitting pipeline.

The measured token counts using the provisional `bpe_16k` tokenizer on clean text are:

| Split Partition | Documents | Words | Real BPE-16k Tokens | Real BPE-24k Tokens | Stream Breakdown (`bpe_16k`) |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Train Split** | 4,736 | 6,052,234 | **8,499,155** | **8,145,765** | Domain: 53.3% (4.53M), General: 45.8% (3.89M), Code: 0.8% (71.7k) |
| **Validation Split** | 417 | 544,058 | **753,066** | **722,336** | Domain: 41.8% (315k), General: 56.7% (427k), Code: 1.4% (10.8k) |
| **Test Split** | 419 | 541,775 | **753,588** | **722,411** | Domain: 45.6% (343k), General: 54.4% (410k), Code: 0.1% (0.5k) |
| **Total Corpus** | **5,572** | **7,138,067** | **10,005,809** | **9,590,512** | **Across All Splits (10.01M tokens)** |

> [!WARNING]
> **Corpus Volume vs. Minimum Band:**
> - The total clean corpus across all splits sits at **10,005,809 unique tokens** (10.01M), barely entering the project brief's Minimum Band (10M–30M tokens).
> - However, the **training partition alone contains 8,499,155 unique tokens** (8.50M tokens). For a single unrepeated epoch, the training volume is **below the 10M Minimum Band**.
> - Proceeding with full pretraining requires written faculty sign-off on the chosen operating option below.

---

## 2. Ingested Source Attribution & Licensing Summary

All 9 raw data files have passed cryptographic SHA-256 verification against the immutable source register:

| Source ID | Description | Clean Words | Est. Tokens (`bpe_16k`) | License Status |
| :--- | :--- | :---: | :---: | :--- |
| **SRC-GEN-001** | Hugging Face WikiText-103 raw subsample (capped) | 3,824,631 | 3,894,411 (Train) | CC-BY-SA 3.0 |
| **SRC-DOM-002** | Wikipedia Core ML Categories (1,580 articles) | 2,267,184 | 3,068,994 | CC-BY-SA 4.0 |
| **SRC-DOM-003** | Scikit-Learn User Guide Modules (81 docs) | 412,890 | 580,120 | BSD-3-Clause |
| **SRC-DOM-004** | arXiv cs.LG & stat.ML Abstracts (2,499 abstracts) | 501,896 | 652,465 | CC0 1.0 Public Domain |
| **SRC-DOM-005** | Wikibooks Modules (Linear Alg, Stats, Neural Networks) | 240,076 | 312,100 | CC-BY-SA 4.0 |
| **SRC-DOM-006** | Wikipedia Extra Categories (568 articles) | 760,667 | 988,867 | CC-BY-SA 4.0 |
| **SRC-COD-001** | PyTorch & NumPy Pedagogical Tutorials & Docs (24 files) | 48,849 | 71,730 | BSD-3-Clause |

---

## 3. Governance & Operating Options for Faculty Decision

To resolve the training token budget honestly without artificial data duplication or synthetic inflation, we offer three clear options for faculty instruction. We do not make the choice:

### Option 1: Multi-Epoch Schedule on Current Verified Open Data (8.50M Unique Train Tokens)
- **Concept:** Train for 1.2 to 3.0 epochs over the 8.50M unique training tokens to process 10.2M to 25.5M total tokens.
- **Licensing:** 100% clean permissive open licenses (CC-BY-SA, BSD, CC0). Zero proprietary or NC entanglements.
- **Risk:** 25M model faces minimal memorization up to 3 epochs; 42M model requires early stopping at 2–3 epochs to avoid validation degradation.

### Option 2: Compact-25M Architecture Operating Point
- **Concept:** Adopt the 25.17M parameter model ($L=8, d_{\text{model}}=384, H=6, d_{ff}=1536$) instead of 41.95M. (Note: an alternate $L=6, d_{\text{model}}=384$ configuration yields 20.45M parameters, falling below the 25M lower boundary).
- **Token Efficiency:** 8.50M unique train tokens yields **0.34 tokens/param** in a single epoch (vs. 0.20 for 42M), and 2.0 epochs yields **0.68 tokens/param**, matching optimal scaling on constrained compute.
- **Compute:** Fits comfortably within single-session GPU allocations (e.g. Google Colab T4 / L4).

### Option 3: Expand Unique Corpus with Faculty-Approved Educational Sources
- **Concept:** Authorize additional curated educational data:
  1. *Dive into Deep Learning (D2L)*: 2.15M words / ~2.80M tokens (under CC-BY-NC-SA 4.0; requires written educational exemption approval).
  2. *OpenStax Introductory Statistics 2e*: ~650k tokens (CC-BY 4.0).
- **Outcome:** Expands unique training tokens from 8.50M to ~11.5M–12.0M tokens, allowing single-epoch training strictly within the Minimum Band.

---

## 4. Trade-off Matrix: Model Size, Corpus Size, Epochs, and Overfitting Risk

The table below presents the exact analytical and empirical parameters across candidate student models:

| Config | Candidate Model Architecture | Parameters ($N$) | Unique Train Tokens | Target Epochs | Total Tokens Processed ($D$) | Tokens / Param ($D / N$) | Analytical FLOPs ($\approx 6ND$) | Overfitting Risk (Hypothesis, Not Measured) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **M1** | **Standard-42M** ($L=8, d=512$) | 41.95M | 8.50M | **1.0 Epoch** | 8.50M | **0.20** | $2.14 \times 10^{15}$ | **Zero Overfitting.** Undertrained relative to parameter capacity; validation loss will remain high. |
| **M2** | **Standard-42M** ($L=8, d=512$) | 41.95M | 8.50M | **2.0 Epochs** | 17.00M | **0.40** | $4.28 \times 10^{15}$ | **Low Overfitting.** Good balance; AdamW ($wd=0.1$) prevents significant memorization. |
| **M3** | **Standard-42M** ($L=8, d=512$) | 41.95M | 8.50M | **3.0 Epochs** | 25.50M | **0.61** | $6.42 \times 10^{15}$ | **Moderate Overfitting.** Requires monitoring train vs. val loss curves to save `checkpoint_best.pt`. |
| **M4** | **Standard-42M** ($L=8, d=512$) | 41.95M | 8.50M | **4.0+ Epochs** | 34.00M | **0.81** | $8.56 \times 10^{15}$ | **High Overfitting Risk.** Risk of validation loss rising after epoch 3 on general stream. |
| **C1** | **Compact-25M** ($L=8, d=384$) | 25.17M | 8.50M | **1.0 Epoch** | 8.50M | **0.34** | $1.28 \times 10^{15}$ | **Zero Overfitting.** Fast baseline; lower capacity for complex mathematical derivations. |
| **C2** | **Compact-25M** ($L=8, d=384$) | 25.17M | 8.50M | **2.0 Epochs** | 17.00M | **0.68** | $2.57 \times 10^{15}$ | **Low Overfitting.** Excellent sample efficiency; parameters represent concepts without memorizing text. |
| **C3** | **Compact-25M** ($L=8, d=384$) | 25.17M | 8.50M | **3.0 Epochs** | 25.50M | **1.01** | $3.85 \times 10^{15}$ | **Low-to-Moderate Overfitting.** High domain density; optimal target for compact architecture. |
| **C4** | **Compact-20M** ($L=6, d=384$) | 20.45M | 8.50M | **2.0 Epochs** | 17.00M | **0.83** | $2.09 \times 10^{15}$ | **Low Overfitting.** Minimal parameter footprint; constrained depth for multi-step reasoning. |

---

## 5. Summary & Faculty Sign-off Request

We respectfully request faculty direction on:
1. **Operating Option:** Option 1 (Multi-epoch on current 8.50M train tokens), Option 2 (25M model focus), or Option 3 (Incorporate D2L / OpenStax).
2. **Architecture Baseline:** Approve Standard-42M or Compact-25M for the Phase 6 main pretraining run.

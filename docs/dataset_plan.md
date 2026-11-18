# Dataset Plan & Compute Budget Estimate

This document defines the token budget, stream composition, data filtering criteria, and compute cost estimates for pretraining the **Standard Band Compact Domain LLM** (25–50M parameters).

---

## 1. Token Budget Overview (Standard Band)

- **Target Model Capacity:** 42.2 Million parameters (8 Decoder Layers, Hidden 512, 8 Heads, Context 512, Vocab 16k).
- **Clean Token Target Budget:** **30,000,000 to 80,000,000 clean tokens (30M – 80M tokens)**.
- **Academic Context:** 
  - Standard Chinchilla-optimal ratio suggests $20\times$ tokens per parameter ($42.2\text{M} \times 20 \approx 844\text{M}$ tokens) for broad generalist pretraining.
  - However, for a **domain-specialized education assistant** operating within undergraduate compute limits, training on **30M – 80M high-quality, dense domain tokens** with multi-epoch repetition (3–5 epochs) achieves high conceptual density and competitive perplexity without compute exhaustion.

---

## 2. Stream Composition Targets

In accordance with Phase 1 governance requirements, pretraining tokens are partitioned into three dedicated streams:

| Stream Category | Target Proportion | Token Budget Range (30M – 80M total) | Primary Source Repositories | Function in Model Learning |
| :--- | :---: | :---: | :--- | :--- |
| **Domain ML Core** | **$\ge 50\%$** | **20M – 45M tokens** | Open ML textbooks (e.g., Bishop PRML, Goodfellow DL, Hastie ESL open summaries), university course notes, official docs (Scikit-Learn, PyTorch, NumPy) | Instills domain terminology, conceptual definitions, loss gradients, and algorithmic logic. |
| **General Anchor** | **$\ge 30\%$** | **12M – 24M tokens** | WikiText-103 raw partition, capped FineWeb-Edu educational sample | Anchors baseline English syntax, grammatical coherence, and general STEM exposition. |
| **Code & Math Formulations** | **$\le 20\%$** | **4M – 16M tokens** | Open-source Python ML implementations (clean pedagogical code), verified LaTeX mathematical derivations | Trains structured syntax, tensor shape operations, and mathematical problem-solving steps. |

---

## 3. Storage & Artifact Footprint Estimates

| Stage | Data Volume Estimate | Storage Location | Notes |
| :--- | :--- | :--- | :--- |
| **Raw Ingested Data** | $\sim 200\text{MB} - 500\text{MB}$ | `data/raw/` | Immutable, read-only permissions, tracked in `source_register.csv`. |
| **Interim Cleaned Text** | $\sim 150\text{MB} - 350\text{MB}$ | `data/interim/` | Normalized Unicode, boilerplate stripped, deduplicated by SHA-256. |
| **Tokenized Binaries (uint16)** | $\sim 60\text{MB} - 160\text{MB}$ | `data/processed/` | Memory-mapped NumPy/PyTorch arrays (16-bit integers for vocab size 16k). |

---

## 4. Compute Plan & Training Estimates

### Theoretical FLOP Accounting
The standard compute estimate for pretraining a decoder-only Transformer is:
$$\text{FLOPs} \approx 6 \times N \times D$$
where:
- $N = 42.2 \times 10^6$ parameters (non-embedding parameters $\approx 33.8\text{M}$)
- $D = 50.0 \times 10^6$ tokens (nominal midpoint of 30M–80M band)

$$\text{Total Training FLOPs} \approx 6 \times (42.2 \times 10^6) \times (50 \times 10^6) \approx 1.27 \times 10^{16} \text{ FLOPs}$$

For a 5-epoch training run over the 50M token corpus ($\approx 250\text{M}$ tokens processed):
$$\text{Total 5-Epoch FLOPs} \approx 6.33 \times 10^{16} \text{ FLOPs}$$

### Estimated Training Wall-Clock Time Across Hardware Profiles

### Compute Profile & Hardware Configuration
- **Hardware Profile:** `[GPU model / Colab / Kaggle / cloud, VRAM, hours available - fill in]`
- **Pretraining Epoch Timing:** Actual wall-clock training durations will be benchmarked on the designated hardware environment upon confirmation of available GPU resources and VRAM.

### Memory & VRAM Footprint Budget (Unmeasured Analytical Estimates)

> [!NOTE]
> All figures below represent **unmeasured theoretical estimates** based on standard parameter precision calculations ($d_{\text{model}}=512, L=8, V=16,384, \text{seq\_len}=512, \text{batch\_size}=32$). Empirical VRAM allocation and CUDA peak memory usage must be profiled and measured during pilot training steps.

- **Model Parameters (FP16):** $42.2\text{M} \times 2 \text{ bytes} \approx 84.4\text{ MB}$ (unmeasured estimate)
- **Optimizer States (AdamW: FP32 master weights + 2 momentum states):** $42.2\text{M} \times 16 \text{ bytes} \approx 675.2\text{ MB}$ (unmeasured estimate)
- **Gradients (FP16/FP32):** $\approx 84.4\text{ MB} - 168.8\text{ MB}$ (unmeasured estimate)
- **Activation Memory (Batch 32, Seq Len 512, 8 Layers):** $\approx 1.8\text{ GB}$ (unmeasured estimate)
- **Estimated Total Working VRAM:** $\mathbf{\sim 2.7\text{ GB} - 3.5\text{ GB}}$ (unmeasured analytical estimate; awaiting hardware measurement on specified device).

---

## 5. Ingestion & Quality Gates
1. **Gate G1 (Phase 1):** Source register populated, cryptographic hashes recorded, raw directory made immutable, token distribution audited against $30/50/20$ target ratios.
2. **Gate G2 (Phase 2):** Document-level split (85/7.5/7.5) with zero leak of validation/test sets, followed by BPE training exclusively on the training split.

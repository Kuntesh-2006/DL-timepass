# Pretraining and Experimental Suite Report (Gate G3)

**Generated:** 2026-11-19 UTC  
**Scope:** Pretraining of Compact Domain LLM (Standard Band: 25–50M parameters)  
**Status:** ⏳ **AWAITING GPU EXECUTION RESULTS** (Configurations & scripts prepared; zero placeholder numbers logged)

---

## 1. Executive Summary & Experimental Design

In strict compliance with **AGENTS.md Rules 1, 2, 3, 5, 7, and 9**, this report evaluates the pretraining of the Compact Domain LLM and four compulsory controlled ablations (**P1–P4**).

All experimental runs share fixed random seeds (`seed=42`), exact input/target shifts, and deterministic cosine learning rate schedules with linear warmup.

### Experimental Suite Matrix
| Experiment ID | Focus / Hypothesis | Configurations Compared | Token Budget | Primary Evaluation Metrics |
| :--- | :--- | :--- | :---: | :--- |
| **MAIN RUN** | Standard Model Pretraining | Standard-42M ($L=8, d=512, H=8$), mixed corpus, context 512, vocab 16k | **30.0M tokens** | Train/Val loss, Perplexity, Throughput, Token-level probe generations |
| **P1** | General-Only vs. Mixed Corpus | (A) 100% General Anchor (`SRC-GEN-001`) vs (B) Domain-Mixed Corpus | **10.0M tokens** each | Domain Val Loss & Perplexity vs. General Val Loss |
| **P2** | Model Capacity Scaling | (A) Compact-25M ($L=8, d=384, H=6$) vs (B) Standard-42M ($L=8, d=512, H=8$) | **10.0M tokens** each | Perplexity vs. Parameter Count, Throughput, Peak VRAM |
| **P3** | Vocabulary Size Efficiency | (A) BPE 16,384 (8.39M embed) vs (B) BPE 24,576 (12.58M embed) | **10.0M tokens** each | Loss per character, Bits-per-Byte (BPB), Speed, Domain term fragmentation |
| **P4** | Context Window Length | (A) Short Context ($T=256$) vs (B) Standard Context ($T=512$) | **10.0M tokens** each | Multi-step mathematical coherence, throughput, peak memory |

---

## 2. Main Run: Standard 42M Pretraining Results

*(Empirical values to be populated strictly from execution logs; placeholder numbers strictly prohibited per AGENTS.md)*

- **Selected Best-Validation Checkpoint (M1)**: `PENDING_RUN`
- **M1 Cryptographic SHA-256 Hash**: `PENDING_RUN`
- **Initial Training Loss (Step 0)**: `PENDING_RUN` (Theoretical: $\ln(16,384) \approx 9.704$)
- **Final Training Loss**: `PENDING_RUN`
- **Best Validation Loss**: `PENDING_RUN`
- **Best Validation Perplexity**: `PENDING_RUN`
- **Average Throughput**: `PENDING_RUN` tokens/sec
- **Peak Hardware Memory**: `PENDING_RUN` MB

---

## 3. P1 Ablation: General-Only vs. Mixed Corpus

| Metric | P1-A: General-Only Corpus (`SRC-GEN-001`) | P1-B: Domain-Mixed Corpus (Mixed) | $\Delta$ (Mixed vs General) |
| :--- | :---: | :---: | :---: |
| **Token Budget** | 10,000,000 | 10,000,000 | 0 |
| **Overall Validation Loss** | *pending* | *pending* | *pending* |
| **Domain Validation Loss** | *pending* | *pending* | *pending* |
| **Domain Perplexity** | *pending* | *pending* | *pending* |
| **General Validation Loss** | *pending* | *pending* | *pending* |

**Analytical Conclusion (P1)**: *Pending run output.*

---

## 4. P2 Ablation: Model Capacity Scaling (25M vs. 42M)

| Metric | Compact-25M ($L=8, d=384, H=6$) | Standard-42M ($L=8, d=512, H=8$) | Ratio (42M / 25M) |
| :--- | :---: | :---: | :---: |
| **Trainable Parameters** | 25,172,352 (25.17M) | 41,951,744 (41.95M) | $1.67\times$ |
| **Token Budget** | 10,000,000 | 10,000,000 | $1.00\times$ |
| **Best Validation Loss** | *pending* | *pending* | *pending* |
| **Validation Perplexity** | *pending* | *pending* | *pending* |
| **Throughput (tokens/sec)** | *pending* | *pending* | *pending* |
| **Peak VRAM Memory (MB)** | *pending* | *pending* | *pending* |
| **Step Time (ms)** | *pending* | *pending* | *pending* |

**Analytical Conclusion (P2)**: *Pending run output.*

---

## 5. P3 Ablation: Vocabulary Size (16k vs. 24k Vocab)

*Note: Because vocabularies differ ($V=16,384$ vs $V=24,576$), raw cross-entropy loss and perplexity cannot be directly compared. Comparisons are made strictly via Loss per Character and Bits-Per-Byte (BPB):*
$$\text{BPB} = \frac{\text{Loss} \times \text{Tokens}}{\text{Bytes} \times \ln(2)}$$

| Metric | Vocab 16,384 (`bpe_16k`) | Vocab 24,576 (`bpe_24k`) | Difference / Assessment |
| :--- | :---: | :---: | :--- |
| **Embedding Parameters ($d=512$)** | 8.39M (19.9% of model) | 12.58M (29.8% of model) | +4.19M static parameters |
| **Token Budget** | 10,000,000 | 10,000,000 | Compute matched |
| **Validation Loss per Character** | *pending* | *pending* | *pending* |
| **Bits-Per-Byte (BPB)** | *pending* | *pending* | *pending* |
| **Throughput (tokens/sec)** | *pending* | *pending* | *pending* |
| **Domain Term Fragmentation (Avg)** | 2.91 pieces | 2.66 pieces | -0.25 pieces (8.5% improvement) |

**Analytical Conclusion (P3)**: *Pending run output.*

---

## 6. P4 Ablation: Context Window Scaling (256 vs. 512)

| Metric | Short Context ($T=256$) | Full Context ($T=512$) | Impact Assessment |
| :--- | :---: | :---: | :--- |
| **Global Batch Size (Tokens/Step)** | 64 seqs = 16,384 tokens | 32 seqs = 16,384 tokens | Matched step token volume |
| **Token Budget** | 10,000,000 | 10,000,000 | Compute matched |
| **Long-Context Validation Loss ($L \ge 512$)** | *pending* | *pending* | *pending* |
| **Throughput (tokens/sec)** | *pending* | *pending* | *pending* |
| **Peak VRAM Memory (MB)** | *pending* | *pending* | *pending* |

**Analytical Conclusion (P4)**: *Pending run output.*

---

## 7. Checkpoint Registry & Integrity Hashes

| Run ID | Best Validation Step | Best Val Loss | Val Perplexity | Checkpoint File | Checkpoint SHA-256 Hash |
| :--- | :---: | :---: | :---: | :--- | :--- |
| **MAIN_RUN (M1)** | *pending* | *pending* | *pending* | `artifacts/checkpoints/main_run/checkpoint_best.pt` | *pending* |
| **P1_GENERAL** | *pending* | *pending* | *pending* | `artifacts/checkpoints/p1_general/checkpoint_best.pt` | *pending* |
| **P1_MIXED** | *pending* | *pending* | *pending* | `artifacts/checkpoints/p1_mixed/checkpoint_best.pt` | *pending* |
| **P2_COMPACT_25M** | *pending* | *pending* | *pending* | `artifacts/checkpoints/p2_compact_25m/checkpoint_best.pt` | *pending* |
| **P3_VOCAB_24K** | *pending* | *pending* | *pending* | `artifacts/checkpoints/p3_vocab_24k/checkpoint_best.pt` | *pending* |
| **P4_CONTEXT_256** | *pending* | *pending* | *pending* | `artifacts/checkpoints/p4_context_256/checkpoint_best.pt` | *pending* |

# Phase 6: Pretraining Plan & Experimental Suite

This document defines the formal experimental design, ablation suite (P1–P4), compute budget tiers, hardware execution strategy, and fault-tolerant auto-resumption protocol for pretraining the Compact Domain LLM.

---

## 1. Experimental Suite: Pretraining Ablations (P1–P4)

In accordance with course governance, four dedicated ablation experiments are defined to evaluate architectural and data curation hypotheses under controlled, reproducible conditions. Each ablation is allocated a **fixed token budget** to ensure fair, compute-matched comparisons.

| Experiment ID | Focus / Hypothesis | Configurations Compared | Fixed Token Budget | Primary Evaluation Metric |
| :--- | :--- | :--- | :---: | :--- |
| **P1** | **General-Only vs. Mixed Corpus** | **(A)** 100% General Anchor (`wikitext-103-raw-v1`)<br>vs.<br>**(B)** Domain-Mixed Corpus (30% Gen / 50% Domain / 20% Code) | **10M tokens** per run | Domain Validation Cross-Entropy & Perplexity on held-out ML split |
| **P2** | **Model Capacity Scaling** | **(A) Compact-25M:** $L=6, d=384, H=6, d_{\text{ff}}=1536$ (~25.1M params)<br>vs.<br>**(B) Standard-42M:** $L=8, d=512, H=8, d_{\text{ff}}=2048$ (~41.95M params) | **10M tokens** per run | Validation Perplexity vs. Parameter Count Efficiency |
| **P3** | **Tokenizer & Vocabulary Impact** | **(A) Vocab 16,384** (embedding: 8.38M params)<br>vs.<br>**(B) Vocab 24,576** (embedding: 12.58M params) | **10M tokens** per run | Token Fertility on 100 ML terms (`domain_terms.txt`) & Target Cross-Entropy |
| **P4** | **Context Window Scaling** | **(A) Short Context:** $\text{seq\_len}=256$<br>vs.<br>**(B) Full Context:** $\text{seq\_len}=512$ | **10M tokens** per run | Multi-step mathematical derivation coherence & throughput (tokens/sec) |

---

## 2. Optional Learning Rate Sweep (Listed Separately)

Prior to launching the full multi-epoch main pretraining run, a localized hyperparameter exploration is conducted optionally across a compact 1M-token slice:
- **Candidate Base Learning Rates:** $[3.0 \times 10^{-4}, 6.0 \times 10^{-4}, 1.0 \times 10^{-3}]$
- **Schedule:** Linear warmup over first 50 steps, followed by Cosine Annealing to $0.1 \times \text{LR}_{\text{base}}$.
- **Objective:** Identify the maximal stable learning rate with non-exploding gradient norms ($\|\mathbf{g}\|_2 \le 1.0$) and monotonic loss descent.

---

## 3. Pretraining Budget Tiers & Main Training Run

The main training run executes multi-epoch pretraining over the curated corpus. To accommodate hardware variability and cloud session preemption limits, four distinct **Budget Tiers** are defined:

| Budget Tier | Target Consumed Tokens | Corpus Epochs (over 30M unique corpus) | Estimated FLOPs ($6ND$) | Status / Hardware Allocation |
| :--- | :---: | :---: | :---: | :--- |
| **Tier 1 (Full Academic Target)** | **120.0M tokens** | 4.0 Epochs | $\approx 3.02 \times 10^{16}$ FLOPs | Recommended for dedicated cloud GPU allocation (Colab Pro / Kaggle T4/A100) |
| **Tier 2 (Moderate Budget)** | **60.0M tokens** | 2.0 Epochs | $\approx 1.51 \times 10^{16}$ FLOPs | Standard target for constrained free-tier cloud sessions |
| **Tier 3 (Minimal Baseline)** | **30.0M tokens** | 1.0 Epoch | $\approx 7.55 \times 10^{15}$ FLOPs | Single full pass through clean deduplicated corpus |
| **Tier 4 (Quick Validation Tier)** | **10.0M tokens** | 0.33 Epochs | $\approx 2.52 \times 10^{15}$ FLOPs | Smoke/pilot end-to-end sanity verification |

---

## 4. Hardware Profiles & Performance Benchmarks

### Measured Host CPU Benchmark (Empirical, Not Extrapolated)
- **Benchmarked Device:** Local Workstation (Intel Core 8-core CPU, x86_64)
- **Execution Script:** `scripts/benchmark_throughput.py` (30 steps, Standard 42M config, batch size 4, seq len 512, FP32)
- **Empirical Measurements (Recorded in `reports/tables/benchmark_cpu.csv`):**
  - **Latency:** **$4,515.76\text{ ms/step}$**
  - **Throughput:** **$453.52\text{ tokens/sec}$**
  - **Peak Memory:** **$1,108.46\text{ MB RAM}$**

### Cloud GPU Profiles (ANALYTICAL ESTIMATES, NOT MEASURED)

> [!WARNING]
> All GPU wall-clock training durations and throughput values listed below are **ANALYTICAL ESTIMATES, NOT MEASURED**. They are theoretical projections based on theoretical tensor-core utilization (25% MFU) and must NOT be interpreted as empirical measurements until `scripts/benchmark_throughput.py` is executed directly on the target CUDA hardware via `scripts/colab_runner.py`.

| Target Accelerator | Target Precision | Analytical Throughput (Estimated) | Tier 1 (120M) Duration (ANALYTICAL ESTIMATE) | Tier 2 (60M) Duration (ANALYTICAL ESTIMATE) |
| :--- | :---: | :---: | :---: | :---: |
| **NVIDIA T4 (16 GB)** | FP16 / BF16 | $\sim 12,000 - 16,000\text{ tok/s}$ *(estimate)* | $\sim 2.1 - 2.8\text{ hours}$ *(estimate)* | $\sim 1.0 - 1.4\text{ hours}$ *(estimate)* |
| **NVIDIA A100 (40 GB)** | BF16 (FlashAttn) | $\sim 45,000 - 65,000\text{ tok/s}$ *(estimate)* | $\sim 30 - 45\text{ minutes}$ *(estimate)* | $\sim 15 - 22\text{ minutes}$ *(estimate)* |

---

## 5. Fault-Tolerant Auto-Resumption Protocol

Because undergraduate pretraining relies on ephemeral cloud instances (Google Colab 12-hour session limits, Kaggle preemption, network disconnections), the training framework enforces automated, bitwise-exact state resumption:

1. **State Captured in `checkpoint_last.pt`:**
   - Model parameter tensors (`model_state_dict`).
   - Optimizer first and second momentum buffers (`optimizer_state_dict`).
   - Learning rate schedule progress (`step`, `lr_multiplier`).
   - GradScaler state for mixed precision (`scaler_state_dict`).
   - Full pseudorandom number generator states (`torch.get_rng_state()`, `torch.cuda.get_rng_state_all()`, `np.random.get_state()`, `random.getstate()`).
   - Exact dataloader position (`epoch`, `batch_idx`, `total_steps_yielded`).
2. **Automated Resumption Execution:**
   - When launching `pretrain.py`, the runner automatically inspects `artifacts/checkpoints/checkpoint_last.pt`.
   - If present, training resumes without loss of training tokens or trajectory drift.
   - Verified by unit test `test_auto_resume_kill_mid_run_matches_loss`: interrupting and reloading reproduced uninterrupted validation loss with $0.00000000$ drift.

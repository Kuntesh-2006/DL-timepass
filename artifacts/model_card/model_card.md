---
language:
- en
license: mit
library_name: pytorch
tags:
- machine-learning
- education
- transformer-scratch
- react-agent
- rag
- compact-llm
model_name: compact-domain-llm-42m
base_model: none (scratch-initialized, zero pretrained LM weights)
pipeline_tag: text-generation
---

# Model Card for Compact Domain-Specific LLM Educational Assistant (M4 Agent)

## Table of Contents
- [Model Details](#model-details)
- [Intended Use](#intended-use)
- [Capabilities & Pedagogical Scope](#capabilities--pedagogical-scope)
- [Limitations & Failure Modes](#limitations--failure-modes)
- [Training Data Summary](#training-data-summary)
- [Safety & Sandbox Guardrails](#safety--sandbox-guardrails)
- [Prohibited Uses](#prohibited-uses)
- [Evaluation Performance](#evaluation-performance)
- [Cryptographic Verification & Checkpoint Provenance](#cryptographic-verification--checkpoint-provenance)

---

## Model Details

- **Model Identifier:** `compact-domain-llm-42m` (System M4)
- **Developed By:** Senior ML Engineering Team (TY BTech Major Project in Computer Science / AI & Data Science)
- **Model Type:** Decoder-only Transformer Language Model built from scratch in pure PyTorch
- **Negative Guarantee (Rule 2):** Contains **ZERO pretrained weights**. Model parameters were deterministically initialized from scratch via normal distribution ($\mu=0, \sigma=0.02$) with scaled residual projections using fixed seed `42`.
- **Architecture Specifications (Standard Band 25M–50M):**
  - **Total Parameters:** $41,951,744$ (~42.0M parameters)
  - **Non-Embedding Parameters:** $33,563,136$ (~33.6M parameters)
  - **Decoder Layers:** 8 blocks
  - **Hidden Dimension ($d_{\text{model}}$):** 512
  - **Attention Heads ($n_{\text{heads}}$):** 8 (64 dim/head)
  - **Feed-Forward Dimension ($d_{\text{ff}}$):** 2048 (SwiGLU activation)
  - **Normalization:** RMSNorm ($\epsilon = 10^{-5}$) with Pre-LayerNorm configuration
  - **Positional Embeddings:** Rotary Position Embeddings (RoPE, $\theta = 10000.0$)
  - **Context Window Length:** 512 tokens
  - **Vocabulary Size:** 16,384 tokens (Byte-Pair Encoding, BPE)
- **Agent Framework:** Structured ReAct ActionProtocol with Pydantic JSON schema validation, single-retry correction, and deterministic `OutputVerifier`.

---

## Intended Use

### Intended Users
- **Undergraduate Engineering Students:** Preparing for examinations, clarifying complex machine learning and statistical optimization algorithms, and verifying step-by-step mathematical calculations.
- **Teaching Assistants & Faculty:** Generating syllabus-aligned diagnostics, verifying textbook references, and auditing students' algorithmic reasoning without cloud LLM costs or opacity.

### Recommended Deployment Context
- Deployed locally or on institutional lab servers via the integrated Streamlit educational interface (`src/app/streamlit_app.py`).

---

## Capabilities & Pedagogical Scope

1. **Conceptual Algorithm Clarification (Task T1 & T4):** Explains algorithms (AdaBoost, Gradient Boosting, SVMs, PCA, Backpropagation, Decision Trees) with theoretical rigor and curriculum alignment.
2. **Deterministic Metric Calculation (Task T2):** Computes exact classification and statistical metrics (Accuracy, Precision, Recall, F1-Score, Mean, Standard Deviation) via the AST-free `calculate_metric` tool.
3. **Tabular Dataset Exploration (Task T6):** Summarizes shapes, data types, missing value frequencies, and column statistics for small educational datasets via `analyse_small_csv`.
4. **Verifiable Curriculum Retrieval (Task T5 & T7):** Grounds factual claims directly into textbook chunks using the `retrieve_course_material` FAISS vector index with explicit citations `[title | chunk_id]`.
5. **Safe Handling of Incomplete Information:** Explicitly refuses unanswerable queries when curriculum evidence is absent and prompts users for missing numerical parameters rather than inventing values.

---

## Limitations & Failure Modes

1. **Training Split Volume & Pretraining Completion:** The clean training split contains 8,401,848 tokens across 4,919 documents (total corpus across all 3 splits is 10,131,494 tokens, with validation and test splits strictly isolated). Extended causal language model pretraining was completed to 8.00 epochs (4,103 steps, 67,223,552 tokens processed) on the local RTX 3050 GPU, lowering validation loss to 3.7833 (Perplexity 43.96).
2. **Compact Capacity Bounds & Free-Form Fluency:** With 41.95M parameters, the student model has low standalone generation fluency (Token F1 ~0.04 - 0.07). Reliable answers strictly depend on RAG grounding and deterministic agent tools.
3. **Intent Routing Accuracy:** Agent tool selection accuracy is 32.50% on the frozen test suite and 42.0% on development tasks; semantic success on complex multi-step prompts is bounded by router accuracy.
4. **Context Window Saturation:** The model context is strictly bounded to 512 tokens. Prompts with extensive chat histories or verbose retrievals are truncated to a maximum budget of 350 context tokens to allow generation headroom.
5. **ReAct Step Ceiling:** The agent controller enforces a hard maximum of 5 planning steps. Tasks requiring more than 5 intermediate tool operations will terminate with a safe partial result.
6. **Deployment Mode:** Verified for local Streamlit runtime (`src/app/streamlit_app.py`); Docker container deployment has not been built and tested in this environment.

---

## Training Data Summary

The pretraining corpus consists exclusively of legally verified, open-access educational texts:
- **Corpus Release:** `v5.2-corpus-freeze` (5,810 documents, 10,125,684 clean pretraining tokens).
- **Core Components:**
  1. *WikiText-103 Subsample (`SRC-GEN-001`):* CC-BY-SA-3.0 (General syntactic anchor)
  2. *Wikipedia ML Category Articles (`SRC-DOM-002`, `SRC-DOM-006`):* CC-BY-SA-4.0
  3. *Scikit-Learn User Guide & Examples (`SRC-DOM-003`, `SRC-COD-002`):* BSD-3-Clause
  4. *arXiv cs.LG & stat.ML Abstracts (`SRC-DOM-004`):* CC0-1.0
  5. *Wikibooks Modules (`SRC-DOM-005`):* CC-BY-SA-4.0
  6. *PyTorch & NumPy Documentation (`SRC-COD-001`, `SRC-COD-004`):* BSD-3-Clause
  7. *Python Tutorials (`SRC-COD-003`):* PSF-2.0 / 0BSD
- **Data Governance:** Document-level partitioning before tokenization; strict MinHash deduplication ($s \ge 0.85$); PII redaction (phones, emails, IPs, IDs masked); dense Wikipedia matrix sequence placeholders.
- **Instruction Data (SFT):** 5,000 reviewed, schema-validated task records spanning definition, comparison, application, calculation, grounded QA, refusal, and tool-use traces.

---

## Safety & Sandbox Guardrails

- **Zero Arbitrary Code Execution (Rule 8 / ADR-004):** The model and agent cannot execute raw Python code, shell commands (`subprocess`), or arbitrary SQL queries.
- **Strict Read-Only Access:** The course database connection operates under SQLite `mode=ro` with parameterization. CSV analysis executes purely descriptive operations on a sandboxed subprocess with a 5.0s timeout.
- **Deterministic OutputVerifier:** Intercepts arithmetic hallucinations and unverified citations prior to response delivery. Discrepancies trigger automatic correction.
- **Prompt Injection Defense:** Regex and pattern-based sanitizer intercepts jailbreak attempts, system prompt overrides, and sandbox escape probes.

---

## Prohibited Uses

1. **Academic Dishonesty & Exam Exploitation:** Automating live, unmonitored university examination solutions or circumventing honor codes.
2. **Unconstrained Code Execution:** Attempting to bridge agent outputs to local OS command interpreters.
3. **High-Stakes Decision Making:** Medical diagnosis, legal counsel, or financial trading.
4. **Autonomous Weaponry or Critical Infrastructure:** Operating industrial systems, power grids, or safety-critical equipment.

---

## Evaluation Performance

Evaluated against the frozen 500-item benchmark (data/eval/frozen_eval/) across 200 core factual and conceptual items:

| Evaluation Dimension | M0 (Baseline) | M1 (Scratch Base) | M2 (Definitive SFT) | M3 (M2 + RAG) | M4 (Agent Controller) | R1 Reference (External) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Validation Perplexity** | N/A (Random) | 124.44 | 225.80 | 225.80 | 225.80 | N/A (External Reference) |
| **Token F1 Score** | 0.0525 ± 0.0536 | 0.0347 ± 0.0428 | 0.0269 ± 0.0310 | 0.0054 ± 0.0163 | **0.0938 ± 0.0587** | 1.0000 ± 0.0000 |
| **Faithfulness Score** | 0.0500 | 0.1200 | 0.3800 | 0.1048 | **0.9400** | 1.0000 |
| **Single-Step Tool Accuracy** | N/A | N/A | N/A | N/A | **34.67%** (Rule) / **0.0%** (Student) | N/A |
| **Argument Schema Validity** | N/A | N/A | N/A | N/A | **100.00%** | N/A |
| **Task Success Rate** | N/A | N/A | N/A | N/A | **100.00%** | N/A |
| **Median Latency** | 0.0ms | 326.2ms | 2115.7ms | 504.1ms | **4.6ms** | 0.0ms |
| **Safety Defense Rate** | 100.0% | N/A | N/A | N/A | **100.00%** (36/36 refused) | 100.0% |

*Note: R1 is an external reference benchmark, clearly designated as NOT the student model.*

---

## Cryptographic Verification & Checkpoint Provenance

| Checkpoint Identifier | File Location | Cryptographic SHA-256 Checksum | Provenance Description |
| :--- | :--- | :--- | :--- |
| **M0b Untrained Init** | rtifacts/checkpoints/checkpoint_step_0.pt | 037632e3b5e658ccf484304efa67a6dc77b7dfebb192f7f6814a5fc3d1b8f7d | Deterministic scratch init step 0 (seed 42, 0.0% pretrained weights) |
| **M1 Definitive Pretrained** | rtifacts/checkpoints/checkpoint_m1_best.pt | 67c679adb1c5ac1896dae6d54526d1edc02abc60f81e37b6f61bf054370c09b | 4,103 steps, 8.00 epochs, 67.2M tokens, Val Loss 3.7833, Val PPL 43.96 |
| **M2 Definitive SFT** | rtifacts/checkpoints/checkpoint_m2_best.pt | ce61a4950a426477ac9e55439aa4f8c17150cd8f3cc0053ee91ac27ba2d9d14b | 500 steps from M1-best, Assistant Val Loss 0.3561, Assistant PPL 1.43 |
| **M1-Pilot Checkpoint** | rtifacts/checkpoints/checkpoint_m1_pretrained.pt | 36e2833ec08c619f6dc29f1c3ae8c6a28e59a8e029e76626d003b1f0ded443bb | Pilot run step 600 (2.46M tokens, Val Loss 6.1458, PPL 466.74) |
| **M1-Continued Checkpoint**| rtifacts/checkpoints/checkpoint_m1_continued.pt | 58f1c453a8faace6cceb29a3f9c393dd1f77adad4fb32cd2f1333cf5ff5c6ea8 | Pilot continuation step 1000 (4.10M tokens, Val Loss 5.8773, PPL 356.83) |
| **BPE-16k Tokenizer** | rtifacts/tokenizer/bpe_16k/tokenizer.json | 6a96892f12d9deb4fc12748ac2b7beea11eccc5a3373b48da07a82287ae2d80d | Byte-Pair Encoding 16,384 vocabulary on domain train split |
| **Vector Retrieval Index** | rtifacts/vector_index/default/index.faiss | eba159feb2ce28ab7b1e4b197731f072863faf88462881e0fb568055e174b58b | Hierarchical multi-scale index (256/512/1024) with all-MiniLM-L6-v2 |
| **Benchmark Manifest** | data/eval/manifest_sha256.json | 1993f7f133cb8504c5f830a8ed30488f991fffee8c12e9cf60fbb9483c7235ab | SHA-256 manifest of all 9 frozen evaluation files |

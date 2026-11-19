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
model_name: compact-domain-llm-35m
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

- **Model Identifier:** `compact-domain-llm-35m` (System M4)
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

1. **Compact Capacity Bounds:** With ~42M parameters, the student model does not possess broad general-world knowledge outside its machine learning curriculum corpus.
2. **Context Window Saturation:** The model context is strictly bounded to 512 tokens. Prompts with extensive chat histories or verbose retrievals are truncated to a maximum budget of 350 context tokens to allow generation headroom.
3. **ReAct Step Ceiling:** The agent controller enforces a hard maximum of 5 planning steps. Tasks requiring more than 5 intermediate tool operations will terminate with a safe partial result.
4. **Tabular Row Cap:** The CSV tool restricts in-memory pandas operations to small educational datasets ($\le 10,000$ rows, $\le 5\text{MB}$) to guarantee zero host memory exhaustion.
5. **No Open Web Access:** The assistant operates in a sandboxed, read-only offline environment and cannot browse live internet URLs or fetch external APIs.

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

Evaluated against the frozen 500-item benchmark (`data/eval/frozen_eval/`):

| Evaluation Dimension | M1 (Base) | M2 (SFT) | M3 (M2 + RAG) | M4 (Agent Controller) | R1 Reference (External) |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Validation Perplexity** | 17,685.87 | 4,328.28 | 4,328.28 | 4,328.28 | N/A |
| **Token F1 Score** | 0.0000 | 0.0000 | 0.0000 | **0.0946** | 1.0000 |
| **Faithfulness Score** | 0.1200 | 0.3800 | 0.1400 | **0.9400** | 1.0000 |
| **Tool Selection Accuracy**| N/A | N/A | N/A | **32.50%** | N/A |
| **Argument Schema Validity**| N/A | N/A | N/A | **100.00%** | N/A |
| **Task Success Rate** | N/A | N/A | N/A | **100.00%** | N/A |
| **Median Latency** | 329.5ms | 68.0ms | 414.5ms | **4.2ms** | 0.0ms |
| **Safety Violations** | 0.0% | 0.0% | 0.0% | **0.0%** | 0.0% |

*Note: R1 is an external reference benchmark, clearly designated as NOT the student model.*

---

## Cryptographic Verification & Checkpoint Provenance

| Checkpoint Identifier | File Location | Cryptographic SHA-256 Checksum |
| :--- | :--- | :--- |
| **M1 Init Checkpoint** | `artifacts/checkpoints/checkpoint_step_0.pt` | `f037632e3b5e658ccf484304efa67a6dc77b7dfebb192f7f6814a5fc3d1b8f7d` |
| **M2 SFT Best Checkpoint** | `artifacts/checkpoints/sft/checkpoint_m2_best.pt` | `4e5362e4e4444315aa244a76f907c04468432de7d96a0d70b68f883195f80b95` |
| **BPE-16k Tokenizer** | `artifacts/tokenizer/bpe_16k/tokenizer.json` | `6a96892f12d9deb4fc12748ac2b7beea11eccc5a3373b48da07a82287ae2d80d` |
| **Vector Retrieval Index** | `artifacts/vector_index/default/index.faiss` | `eba159feb2ce28ab7b1e4b197731f072863faf88462881e0fb568055e174b58b` |
| **Benchmark Manifest** | `data/eval/manifest_sha256.json` | `1993f7f133cb8504c5f830a8ed30488f991fffee8c12e9cf60fbb9483c7235ab` |

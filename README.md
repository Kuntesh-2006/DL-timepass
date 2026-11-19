# Domain-Specific Compact LLM with Agentic RAG Layer
## Undergraduate Machine Learning Education Assistant

[![Tests](https://img.shields.io/badge/pytest-224%20passed-brightgreen.svg)](tests/)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-ee4c2c.svg)](https://pytorch.org/)
[![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Release](https://img.shields.io/badge/release-v12.0--release-blueviolet.svg)](reports/evaluation_report.md)

A domain-specific, decoder-only language model (41.95M parameters) engineered **strictly from scratch** in pure PyTorch, augmented with an isolated Retrieval-Augmented Generation (RAG) index and a deterministic, sandboxed agentic tool-use layer designed for Third-Year (TY) BTech Machine Learning education.

---

## 🎯 Architecture Overview & Standard Band Specifications

The model adheres strictly to the **Standard Band** design constraints:

| Specification Parameter | Value / Implementation |
| :--- | :--- |
| **Model Type** | Decoder-Only Transformer (Pure PyTorch, zero HuggingFace AutoModel student weights) |
| **Parameter Budget** | **41,951,744** Parameters (Standard Band: 25–50M; Non-embedding: 33,563,136) |
| **Number of Layers** | 8 Decoder Layers (`n_layers = 8`) |
| **Hidden Dimension ($d_{\text{model}}$)** | 512 (`d_model = 512`) |
| **Attention Heads** | 8 Heads (`n_heads = 8`, $d_k = 64$) |
| **Feed-Forward Dimension** | 2048 ($4 \times d_{\text{model}}$) with SwiGLU activation |
| **Context Window Length** | 512 tokens (`max_seq_len = 512`) |
| **Vocabulary Size** | 16,384 tokens (Domain-trained Byte-Pair Encoding) |
| **Position Embeddings** | Rotary Position Embeddings (RoPE, $\theta = 10000.0$) |
| **Normalization** | RMSNorm ($\epsilon = 10^{-5}$) with Pre-LayerNorm configuration |
| **Weight Initialization** | Fixed Seed 42, Truncated Normal ($\sigma = 0.02$) with scaled residuals |
| **Initial Checkpoint Hash** | SHA-256: `f037632e3b5e658ccf484304efa67a6dc77b7dfebb192f7f6814a5fc3d1b8f7d` |

---

## 🛡️ Non-Negotiable Engineering Rules

1. **Custom Domain Tokenizer:** The BPE tokenizer is trained exclusively on the domain training split. Pretrained LLM tokenizers are never used as the primary tokenizer.
2. **Strict Scratch Initialization:** Model weights are initialized purely from random normal/uniform distributions using a deterministic seed (`seed=42`). No pretrained checkpoint weights are ever loaded for the student model. Initial seeds, configuration dumps, and initial checkpoint SHA-256 hashes are immutable artifacts.
3. **Pure PyTorch Core:** Transformer blocks, causal multi-head self-attention, and positional encodings are implemented in basic PyTorch (`torch.nn.Module`). HuggingFace `AutoModel` is strictly prohibited for the student model.
4. **Declared External Components:** External models are permitted exclusively under two declared conditions:
   - (a) High-capacity teacher model (for candidate synthetic dataset generation with declared generator, prompt version, and validation pipeline).
   - (b) Small sentence-embedding model (`sentence-transformers/all-MiniLM-L6-v2`) for retrieval embedding.
   All external models are declared in [`docs/external_components.md`](docs/external_components.md).
5. **No Metric Fabrication:** Zero synthetic or fabricated benchmark results. Unrun stages are explicitly marked pending. Every reported metric is derived directly from prediction files.
6. **Provenance & License Manifests:** Every ingested source is hashed (SHA-256) and license-verified in `data/manifests/source_register.csv`.
7. **Document-Level Splitting:** Dataset splitting occurs at the source document level before chunking and tokenization to guarantee zero evaluation leakage.
8. **Sandboxed Tool Execution:** The agent never executes arbitrary model-generated Python, Bash, or raw SQL. Only allowlisted, schema-validated JSON tools with read-only access, a hard 5-step limit, and strict timeouts are permitted.
9. **Reproducibility:** Seed pinning across Python, NumPy, and PyTorch. Fully configuration-driven execution via YAML. Checkpoint registry and MLOps provenance lookups recorded.
10. **Code Quality:** Comprehensive unit tests (220+ tests), typed function signatures, docstrings, and modular design.

---

## 🚀 Exact Verification & Execution Commands

### 1. Environment Installation
```bash
git clone <repo-url>
cd domain-llm-agent
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Smoke Run
Runs end-to-end model initialization, forward pass, AST-free tools, and agent controller verification:
```bash
python scripts/run_smoke_test.py
```

### 3. Custom Tokenizer Demo
Tokenizes educational ML passages, computes domain fertility, and checks round-trip reconstruction:
```bash
python -m src.tokenizer.demo --text "Gradient descent with backpropagation minimizes cross-entropy loss."
```

### 4. Architecture & Unit Tests
Executes the full PyTorch transformer block, causal attention, and RMSNorm unit test suite:
```bash
pytest tests/unit/test_model.py -v
```

### 5. Model Generation (M1 Base vs M2 SFT)
Runs autoregressive generation directly with the base untrained checkpoint (M1) or instruction-tuned SFT checkpoint (M2):
```bash
# Untrained Base Model (M1)
python -m src.model.generation --system m1 --prompt "Explain the purpose of backpropagation:"

# Instruction-Tuned Student Model (M2)
python -m src.model.generation --system m2 --prompt "Explain the purpose of backpropagation:"
```

### 6. Course Material Retrieval Demo
Queries the FAISS vector index and BM25 lexical retriever across course textbook chunks with citations:
```bash
python -m src.retrieval.retrieve --query "What is AdaBoost?" --top_k 2 --method bm25
```

### 7. ReAct Agent Controller Demo
Plans and executes multi-step metric calculation, input validation, and OutputVerifier checks:
```bash
python -m src.agent.planner --query "Calculate classification metrics for TP=80, FP=20, FN=40."
```

### 8. Full Evaluation Suite
Runs the frozen 500-item evaluation benchmark across M0 to M4 and reference R1:
```bash
# Python Master Runner
python scripts/run_eval.py

# Bash Reproducibility Script
bash scripts/run_eval.sh
```

### 9. Faculty Protocol Demonstration
Executes all 10 faculty inspection items (unseen tokenization, model loading with init hash, M1 vs M2 generation, retrieval on dynamic document, calculation, CSV, multi-step agent, refusal on invented concept, prompt injection defense, and forced tool error):
```bash
python scripts/faculty_demo.py
```

### 10. Interactive Streamlit Education Assistant
Launches the full interactive tutoring interface with source panels, collapsible traces, progress indicators, CSV upload, and safe failure demonstrations:
```bash
streamlit run src/app/streamlit_app.py
```

---

## 📂 Repository Layout

```text
domain-llm-agent/
├── configs/                  # Config-driven execution manifests
│   ├── data.yaml             # Corpus paths, licenses, and preprocessing specs
│   ├── tokenizer.yaml        # BPE training parameters, special tokens, vocab size
│   ├── model.yaml            # Transformer architecture dimensions
│   ├── train.yaml            # Pretraining and SFT hyperparameter schedules
│   └── agent.yaml            # ReAct agent parameters, timeouts, and tool allowlists
├── data/
│   ├── raw/                  # Unprocessed domain documents (gitignored)
│   ├── interim/              # Normalized, filtered text corpora
│   ├── processed/            # Tokenized binary splits (train / val / test)
│   ├── manifests/            # SHA-256 hashes, licenses, provenance records
│   └── eval/                 # 500-item frozen evaluation benchmark suite
├── src/
│   ├── data/                 # Ingest, clean, deduplicate, document split
│   ├── tokenizer/            # BPE tokenizer trainer, evaluator, and demo CLI
│   ├── model/                # Pure PyTorch attention, block, transformer, generation
│   ├── training/             # Pretraining loop, SFT trainer, checkpointing, logging
│   ├── retrieval/            # Chunking, MiniLM embeddings, vector indexing, reranking
│   ├── agent/                # ReAct planner, JSON schemas, router, state, verifier
│   ├── tools/                # Allowlisted tools: retrieval, calculate_metric, csv, sql
│   ├── safety/               # Prompt injection defense, input/output validation, PII redaction
│   ├── mlops/                # Checkpoint registry and model-to-data provenance lookup
│   └── app/                  # Interactive Streamlit education assistant interface
├── tests/
│   ├── unit/                 # Unit tests for model, tokenizer, data, tools, app, mlops
│   ├── integration/          # Pipeline end-to-end integration tests
│   └── safety/               # Jailbreak resistance, schema compliance, timeout tests
├── reports/                  # Figures, benchmark tables, error analyses, technical report
├── artifacts/                # Tokenizer files, checkpoints, vector index, model card
├── docs/                     # Project proposal, external components, ADR decisions
├── scripts/                  # Shell scripts for smoke test, eval, and faculty demo
└── Dockerfile                # Production container deployment
```

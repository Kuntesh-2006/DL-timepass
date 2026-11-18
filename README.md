# Domain-Specific Compact LLM with Agentic RAG Layer
## Undergraduate Machine Learning Education Assistant

[![Tests](https://img.shields.io/badge/pytest-passing-brightgreen.svg)](tests/)
[![Python 3.10+](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-ee4c2c.svg)](https://pytorch.org/)
[![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)

A domain-specific, decoder-only language model (25–50M parameters) engineered **strictly from scratch** in pure PyTorch, augmented with an isolated Retrieval-Augmented Generation (RAG) index and a deterministic, sandboxed agentic tool-use layer designed for Third-Year (TY) BTech Machine Learning education.

---

## 🎯 Architecture Overview & Standard Band Specifications

The model adheres strictly to the **Standard Band** design constraints:

| Specification Parameter | Value / Implementation |
| :--- | :--- |
| **Model Type** | Decoder-Only Transformer (Pure PyTorch, zero HuggingFace AutoModel student weights) |
| **Parameter Budget** | ~35.4M Parameters (Standard Band: 25–50M) |
| **Number of Layers** | 8 Decoder Layers (`n_layers = 8`) |
| **Hidden Dimension ($d_{\text{model}}$)** | 512 (`d_model = 512`) |
| **Attention Heads** | 8 Heads (`n_heads = 8`, $d_k = 64$) |
| **Feed-Forward Dimension** | 2048 ($4 \times d_{\text{model}}$) with SwiGLU / GELU activations |
| **Context Window Length** | 512 tokens (`max_seq_len = 512`) |
| **Vocabulary Size** | 16,384 tokens (Domain-trained Byte-Pair Encoding) |
| **Position Embeddings** | Rotary Position Embeddings (RoPE) / Learned Sinusoidal |
| **Normalization** | Pre-LayerNorm / RMSNorm with residual connections |
| **Weight Initialization** | Fixed Seed 42, Xavier/Kaiming uniform, first-checkpoint SHA256 recorded |

---

## 🛡️ Non-Negotiable Engineering Rules

1. **Custom Domain Tokenizer:** The BPE tokenizer is trained exclusively on the domain training split. Pretrained LLM tokenizers are never used as the primary tokenizer.
2. **Strict Scratch Initialization:** Model weights are initialized purely from random normal/uniform distributions using a deterministic seed (`seed=42`). No pretrained checkpoint weights are ever loaded for the student model. Initial seeds, configuration dumps, and initial checkpoint SHA-256 hashes are immutable artifacts.
3. **Pure PyTorch Core:** Transformer blocks, causal multi-head self-attention, and positional encodings are implemented in basic PyTorch (`torch.nn.Module`). HuggingFace `AutoModel` is strictly prohibited for the student model.
4. **Declared External Components:** External models are permitted exclusively under two declared conditions:
   - (a) High-capacity teacher model (for candidate synthetic dataset generation with declared generator, prompt version, and validation pipeline).
   - (b) Small sentence-embedding model (`sentence-transformers/all-MiniLM-L6-v2`) for retrieval embedding.
   All external models are declared in [`docs/external_components.md`](docs/external_components.md).
5. **No Metric Fabrication:** Zero synthetic or fabricated benchmark results. Unrun stages are explicitly marked pending. Every reported metric is tagged `[pilot]`, `[synthetic]`, or `[final]`.
6. **Provenance & License Manifests:** Every ingested source is hashed (SHA-256) and license-verified in `data/manifests/corpus_manifest.json`.
7. **Document-Level Splitting:** Dataset splitting occurs at the source document level before chunking and tokenization to guarantee zero evaluation leakage.
8. **Sandboxed Tool Execution:** The agent never executes arbitrary model-generated Python, Bash, or raw SQL. Only allowlisted, schema-validated JSON tools with read-only access, a hard 5-step limit, and strict timeouts are permitted.
9. **Reproducibility:** Seed pinning across Python, NumPy, and PyTorch. Fully configuration-driven execution via YAML.
10. **Code Quality:** Comprehensive unit tests, typed function signatures, docstrings, and modular design.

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
│   └── eval/                 # Curated domain benchmark datasets
├── src/
│   ├── data/                 # Ingest, clean, deduplicate, document split
│   ├── tokenizer/            # BPE tokenizer trainer and fertility evaluator
│   ├── model/                # Pure PyTorch attention, block, transformer, generation
│   ├── training/             # Pretraining loop, SFT trainer, checkpointing, logging
│   ├── retrieval/            # Chunking, MiniLM embeddings, vector indexing, reranking
│   ├── agent/                # ReAct planner, JSON schemas, router, state, verifier
│   ├── tools/                # Allowlisted tools: retrieval, calculator, csv, sql
│   ├── safety/               # Prompt injection defense, input/output validation, PII redaction
│   └── app/                  # Interactive Streamlit education assistant interface
├── tests/
│   ├── unit/                 # Unit tests for model, tokenizer, data, tools
│   ├── integration/          # Pipeline end-to-end integration tests
│   └── safety/               # Jailbreak resistance, schema compliance, timeout tests
├── reports/                  # Figures, benchmark tables, and error analyses
├── artifacts/                # Tokenizer files, checkpoints, vector index, model card
├── docs/                     # Project proposal, external components, ADR decisions
└── scripts/                  # Shell scripts for smoke test and deterministic evaluation
```

---

## ⚡ Quickstart

### 1. Environment Setup

```bash
git clone <repo-url>
cd domain-llm-agent
python -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 2. Run Smoke Test

```bash
# Execute unit tests and model smoke test
make smoke
# or via pytest directly:
pytest tests/ -v
```

### 3. Launch the Streamlit Education Assistant

```bash
streamlit run src/app/streamlit_app.py
```

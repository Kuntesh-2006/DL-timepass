# Academic Submission & Integrity Declaration

**Project Title:** Compact Domain-Specific Language Model with Agentic RAG Layer for Undergraduate Machine Learning Education  
**Academic Degree:** Third Year (TY) Bachelor of Technology in Computer Science / Artificial Intelligence & Data Science  
**Academic Milestone:** Final Major Project Release (Phase 12)  
**Date:** November 2026  

---

## 1. Negative Guarantee: Student Model Isolation (Rule 2 & Rule 3)

We, the student engineering team, solemnly declare and certify:
- **Zero Pretrained Language Model Weights:** The student model (`compact-domain-llm-35m` / `compact-domain-llm-42m`) contains **strictly zero pretrained weights**. No pretrained checkpoints (e.g., Llama, Mistral, GPT-2, BERT, Gemma) were loaded, fine-tuned, or adapted as the student base model.
- **Scratch Architecture in Pure PyTorch:** All Transformer layers—causal multi-head self-attention, rotary position embeddings (RoPE), SwiGLU feed-forward networks, and RMSNorm—were implemented from scratch using basic `torch.nn.Module` primitives without HuggingFace `AutoModel` abstractions.
- **Deterministic Random Initialization:** The model weights were deterministically initialized from scratch using truncated normal distribution ($\mu=0, \sigma=0.02$) with scaled residual projections using fixed random seed `42`.
- **Cryptographic Audit Trail:** The initial untrained checkpoint was hashed prior to any optimization step:
  - **File:** `artifacts/checkpoints/checkpoint_step_0.pt`
  - **SHA-256:** `f037632e3b5e658ccf484304efa67a6dc77b7dfebb192f7f6814a5fc3d1b8f7d`
  - **Logged Evidence:** Recorded in `artifacts/checkpoints/init_manifest.json` and `artifacts/checkpoints/registry.json`.

---

## 2. External Code & Software Libraries

All external third-party software libraries utilized in the workspace are standard open-source research and engineering tools:

| Library Name | Version Pin | License | Declared Purpose |
| :--- | :--- | :--- | :--- |
| **PyTorch** | `2.1+` | BSD-3-Clause | Tensor computing and backpropagation primitives |
| **Tokenizers** | `0.21.0` | Apache-2.0 | Byte-Pair Encoding training and tokenization engine |
| **FAISS (faiss-cpu)**| `1.16.0` | MIT | In-memory similarity search over dense curriculum vectors |
| **rank_bm25** | `0.2.2` | Apache-2.0 | Lexical BM25Okapi scoring for hybrid RAG fusion |
| **Pydantic** | `2.14.3` | MIT | Strict JSON schema validation for agent tool dispatch |
| **Streamlit** | `1.56.0` | Apache-2.0 | Interactive web interface for student tutoring |
| **Datasketch** | `2.0.0` | MIT | MinHash LSH deduplication across text documents |
| **Scikit-Learn** | `1.3+` | BSD-3-Clause | Evaluation metric calculations and baseline comparisons |
| **NumPy & Pandas**| `>=1.24, >=2.0` | BSD-3-Clause | Array operations and tabular dataset parsing |
| **Pytest** | `9.1.1` | MIT | Unit, integration, and safety test harness |

---

## 3. External Datasets & Text Corpora

Every raw text source entering the pretraining corpus was verified for open-access licensing and recorded in `data/manifests/source_register.csv`:

| Source ID | Dataset / Documentation Source | Declared License | Role in Pipeline |
| :--- | :--- | :--- | :--- |
| `SRC-GEN-001` | WikiText-103 Subsample | CC-BY-SA-3.0 | General English background anchor (15% share) |
| `SRC-DOM-002` | Wikipedia Machine Learning Categories | CC-BY-SA-4.0 | Foundational ML concepts and definitions |
| `SRC-DOM-003` | Scikit-Learn Official User Guide | BSD-3-Clause | Algorithm theory, loss formulations, and APIs |
| `SRC-DOM-004` | arXiv cs.LG & stat.ML Abstracts | CC0-1.0 (Public Domain) | Contemporary machine learning research summaries |
| `SRC-DOM-005` | Wikibooks Curated Modules | CC-BY-SA-4.0 | Linear algebra, calculus, and neural network foundations |
| `SRC-DOM-006` | Wikipedia Additional Categories | CC-BY-SA-4.0 | Optimization theory and information theory |
| `SRC-COD-001` | PyTorch & NumPy Documentation | BSD-3-Clause | Pedagogical tensor operations and mechanics |
| `SRC-COD-002` | Scikit-Learn Example Scripts | BSD-3-Clause | Practical machine learning modeling pipelines |
| `SRC-COD-003` | Python Tutorials & Standard Library Docs | PSF-2.0 / 0BSD | Core programming language semantics |
| `SRC-COD-004` | NumPy User Guide & Tutorials | BSD-3-Clause | Array broadcasting and vectorized computation |
| *Eval Benchmark*| SciQ & AI2 ARC (Train splits only) | CC-BY-NC-4.0 / CC-BY-SA-4.0 | Filtered instruction templates (0 test leakage) |

---

## 4. Declared Pretrained Components (Rule 4)

In accordance with Rule 4, external pretrained weights are strictly prohibited in the student runtime with the sole exception of declared auxiliary models documented in `docs/external_components.md`:

1. **Declared Dense Sentence-Embedding Model:**
   - **Model:** `sentence-transformers/all-MiniLM-L6-v2` (~22.7M parameters)
   - **License:** Apache License 2.0
   - **Declared Role:** Feature extraction only. Used exclusively to compute static vector embeddings for course textbook chunks in `artifacts/vector_index/`. Weights are frozen and completely separated from the student model.
2. **Declared Cross-Encoder Reranker Model:**
   - **Model:** `cross-encoder/ms-marco-MiniLM-L-6-v2` (~22.7M parameters)
   - **License:** Apache License 2.0
   - **Declared Role:** Optional re-scoring of candidate retrieved passages during hybrid RAG retrieval.
3. **Declared Offline Teacher Model:**
   - **Model:** `Meta-Llama-3-70B-Instruct`
   - **License:** Meta Llama 3 Community License Agreement
   - **Declared Role:** Offline candidate synthetic instruction dataset generation. Never present in the runtime inference graph. All generated records undergo deterministic heuristic filtering and human verification before inclusion.

---

## 5. AI-Assisted Content Declaration

In adherence to academic integrity policies:
- **Interactive Coding Assistant:** An agentic AI coding assistant (Google DeepMind Antigravity) was utilized interactively during project development.
- **Scope of AI Assistance:** Assisting in repository scaffolding, boilerplate test writing, regex pattern refinement, LaTeX math formatting, and CI/CD script composition.
- **Human Authorship & Rigor:** The core Transformer implementation, mathematical derivations, verification logic, experimental protocol, and error analyses were reviewed, validated, and debugged by the student engineering team. All reported metrics represent actual empirical executions on physical hardware.

---

## 6. Attestation of Academic Integrity

We hereby attest that the work presented in this repository represents our own implementation, that all sources and external software have been appropriately attributed, and that zero fraudulent or fabricated numbers exist in our project reports.

## 7. Submission Compliance Attestation

In accordance with academic standards and objective audit criteria, the project status is formally attested as:
- **Architectural, Safety, RAG & Agentic Implementation:** **FULLY COMPLIANT** (Scratch Transformer, zero external LM weights, Pydantic tool safety, hybrid RAG, deterministic ReAct loop, 224/224 unit tests pass).
- **Evaluation Discipline & Anti-Leakage:** **FULLY COMPLIANT** (100% frozen evaluation integrity, verified zero test-set leakage).
- **Pretraining Completion:** **COMPLETED** (Traversed **67,223,552 tokens** across 4,103 steps representing 8.00 epochs over the training shard on local RTX 3050 GPU, lowering full validation loss to 3.7833 / Perplexity 43.96).
- **Training Corpus Volume:** Active clean training split is **8,401,848 tokens** across 4,919 documents (total corpus across all 3 splits is 10,131,494 tokens, with validation and test splits strictly isolated per anti-leakage rules).
- **Faculty Evaluation Summary:** All mandatory deliverables, checkpoints, logs, and empirical benchmark evaluations are presented factually for faculty review and evaluation.

**Student Engineering Team:**  
1. Senior Student ML Engineer (Project Lead)  
2. Core Model Architecture & Systems Engineer  
3. Data Governance & Retrieval Specialist  

*Certified and Submitted for Faculty Evaluation — November 2026*

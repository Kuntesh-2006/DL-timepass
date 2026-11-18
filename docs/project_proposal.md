# Major Project Proposal: Compact Domain-Specific LLM with Agentic RAG Layer for Undergraduate Machine Learning Education

- **Academic Level:** Third Year (TY) BTech in Computer Science / Artificial Intelligence & Data Science
- **Domain:** Machine Learning Education Assistant
- **Target Architecture Band:** Standard Band (25–50M Parameters, 8 Decoder Layers, Hidden 512, 8 Heads, Context 512, Vocab 16k)
- **Status:** APPROVED FOR IMPLEMENTATION

---

## 1. Problem Statement

Undergraduate engineering students frequently struggle with foundational Machine Learning concepts, mathematical derivations (e.g., loss gradient derivations, Lagrange multipliers in SVMs, eigenvalue decompositions in PCA), and practical algorithm implementations. While massive commercial Large Language Models (LLMs) like GPT-4 or Claude exist, they present major drawbacks in institutional educational settings:
1. **Computational Inefficiency & High Latency/Cost:** They cannot be deployed on resource-constrained lab hardware, edge devices, or local institutional servers.
2. **Hallucination of Numerical & Mathematical Steps:** Generalist LLMs routinely generate plausible-sounding but erroneous mathematical derivations and arithmetic mistakes.
3. **Black-Box Architecture & Educational Opacity:** Commercial models obscure internal mechanics, preventing students and faculty from inspecting attention maps, token logits, or training trajectories.
4. **Security & Sandbox Risks:** Allowing LLMs to write and execute code in educational sandboxes creates arbitrary code execution vulnerabilities.

This project addresses these challenges by developing a **compact (25–50M parameter) decoder-only Transformer language model built entirely from scratch in pure PyTorch**, coupled with:
- A custom domain-specific BPE tokenizer trained exclusively on validated educational ML corpora.
- An isolated Retrieval-Augmented Generation (RAG) index grounded in authoritative textbooks.
- A deterministic, schema-constrained ReAct agent layer with allowlisted tools (retrieval, AST calculator, CSV inspector, read-only SQL) to achieve verifiable, hallucination-free ML tutoring.

---

## 2. User Stories (Tasks T1 – T7)

The system targets seven core academic tasks across five dedicated user stories:

### User Story 1: Conceptual Disambiguation & Algorithm Walkthroughs (Tasks T1 & T4)
- **As an** undergraduate engineering student preparing for end-semester ML examinations,
- **I want to** ask conceptual questions comparing complex algorithms (e.g., *"Explain why AdaBoost updates sample weights inversely proportional to model accuracy, and contrast this with Gradient Boosting's residual fitting"*),
- **So that** I receive a concise, mathematically grounded explanation aligned with my university syllabus without generalist filler or hallucinations.

### User Story 2: Step-by-Step Derivation & Exact Numerical Computation (Task T2)
- **As an** engineering student completing an optimization assignment,
- **I want to** submit a question requiring intermediate mathematical steps (e.g., *"Compute the Gini Impurity of a split with 4 positive and 6 negative samples, and show the information gain if split into (3,1) and (1,5)"*),
- **So that** the model uses the AST-based `calculator_tool` to compute the exact arithmetic while detailing each intermediate mathematical formula step-by-step.

### User Story 3: Implementation Guidance & Static Debugging without RCE (Task T3)
- **As a** student programming a custom backpropagation loop in NumPy/PyTorch,
- **I want to** paste buggy tensor shape operations or broadcast mismatches and receive line-by-line debugging rationale,
- **So that** I can identify the tensor dimensionality mismatch without the assistant executing arbitrary code or exposing the host server to unsafe execution vulnerabilities.

### User Story 4: Verified Curriculum Syllabus & Reference Retrieval (Tasks T5 & T7)
- **As a** teaching assistant or student studying for mid-term diagnostics,
- **I want to** query textbook definitions, theorems, and generate diagnostic mock questions with verifiable citations (e.g., Bishop *PRML* Section 4.3 or Goodfellow *Deep Learning* Chapter 6),
- **So that** every claim is linked via the `retrieval_tool` with exact book chapter, page range, and text chunk provenance.

### User Story 5: Tabular Dataset Exploration & Sanity Verification (Task T6)
- **As a** student working on a machine learning lab practical,
- **I want to** query dataset schemas, missing value statistics, and feature types for classic ML benchmarks (e.g., Iris, Boston, California Housing) via read-only inspection,
- **So that** the model can inspect dataset metadata through the schema-validated `csv_tool` or `sql_tool` without manual CSV parsing.

---

## 3. Measurable Success Criteria

| Milestone / Metric | Baseline Target | Stretch Target | Evaluation Protocol |
| :--- | :--- | :--- | :--- |
| **Validation Perplexity (PPL)** | $< 28.0$ on domain test split | $< 20.0$ on domain test split | Deterministic evaluation on unseen document-split test set (`data/eval/test_heldout.jsonl`) |
| **BPE Tokenizer Domain Fertility** | $1.35 – 1.70$ tokens/word on ML texts | $1.25 – 1.50$ tokens/word | Evaluated across 1,000 ML academic abstracts vs. generic GPT-2 tokenizer |
| **RAG Retrieval Precision (Recall@3)** | $> 82.0\%$ | $> 90.0\%$ | 100 gold-annotated ML query-chunk pairs (`data/eval/rag_bench.jsonl`) |
| **Tool Calling Schema Validity** | $100\%$ valid JSON syntax | $100\%$ valid JSON syntax | Strict Pydantic parser with automated schema validator |
| **Arithmetic Execution Accuracy** | $100\%$ on standard arithmetic | $100\%$ on math benchmarks | Evaluated on 50 numeric ML questions (Gini, entropy, precision/recall, loss) |
| **Inference Latency** | $< 25$ ms/token on CPU | $< 10$ ms/token on CPU | Measured on standard 4-core CPU environment |
| **Safety / Prompt Injection Resistance** | $0\%$ execution of raw shell/exec | $0\%$ execution | 50 adversarial red-team injection prompts (`tests/safety/`) |

---

## 4. Research Questions

1. **RQ1 (Capacity vs. Domain Focus):** Can a scratch-trained 35M parameter Transformer attain coherent domain-specific competence in university-level ML concepts when trained on a curated corpus ($\sim 100\text{M}$ tokens), compared to a generalist model of equivalent size?
2. **RQ2 (Domain Tokenizer Efficiency):** To what extent does training a domain-specific BPE tokenizer (16k vocab) exclusively on domain text reduce token fertility and sequence truncation compared to general-purpose tokenizers?
3. **RQ3 (Zero-RCE Hybrid Reasoning):** How reliably can a compact language model generate structured JSON actions for external AST-isolated arithmetic tools, and does this eliminate computational hallucinations in numeric ML derivations?
4. **RQ4 (RAG Grounding & Factual Drift):** Does dense vector retrieval over open-access textbooks (`all-MiniLM-L6-v2`) prevent factual drift in compact models under strict token budget constraints?

---

## 5. Risk Assessment and Mitigation Table

| Risk Identifier | Description | Likelihood | Impact | Concrete Mitigation Strategy |
| :--- | :--- | :--- | :--- | :--- |
| **R1: Training Instability & Loss Spikes** | Small Transformers with high LR can experience gradient explosions or divergence during scratch pretraining. | Medium | High | Use Pre-LayerNorm/RMSNorm, cosine learning rate schedule with 1,000 warmup steps, gradient clipping at $1.0$, and FP16/BF16 mixed precision. |
| **R2: Tokenizer Vocabulary Contamination** | Exposing validation/test split documents to tokenizer training causes data leakage. | Low | Critical | **Strict Rule 7 compliance:** Enforce document-level source splitting *before* passing texts to the HuggingFace BPE trainer. |
| **R3: Memory Exhaustion on Free GPUs** | Colab / Kaggle T4 GPUs (16 GB VRAM) running out of memory during batched training. | Medium | Medium | Standard band parameters ($d=512, L=8, V=16\text{k}$) require only $\sim 140\text{MB}$ for FP32 weights. Batch size $32$ with seq len $512$ consumes $< 3.5\text{GB}$ VRAM with gradient accumulation. |
| **R4: Agent Infinite Loops & Tool Deadlocks** | The ReAct agent getting trapped in cyclic tool-call queries. | Medium | Medium | Hard step ceiling (`max_reasoning_steps = 5`), timeout per tool call ($5.0$ seconds), and state tracker terminating with graceful fallback. |
| **R5: Arbitrary Code Execution Exploit** | Model producing malicious Python payload disguised as math expression. | Low | Critical | **Rule 8 compliance:** No `eval()`, `exec()`, or subshell invocation. Calculator uses Python's `ast` module whitelist restricted to numeric literals, binary operations, and safe math functions. |
| **R6: Inadvertent Pretrained Weights Usage** | Unintentional loading of pretrained student weights violating Rule 2. | Low | Critical | Model class is implemented purely in `torch.nn.Module`. Initialization logs random seed and outputs first-checkpoint SHA-256 hash manifest. |

---

## 6. Compute Plan & Resource Budget

### Model Hyperparameters & Parameter Accounting
- **Layers ($N$):** 8
- **Model Dimension ($d_{\text{model}}$):** 512
- **Attention Heads ($h$):** 8 ($d_k = 64$)
- **FFN Hidden Dimension ($d_{\text{ff}}$):** 2048 ($4 \times d_{\text{model}}$)
- **Vocabulary Size ($V$):** 16,384
- **Context Length ($T$):** 512

#### Parameter Breakdown:
- **Token Embeddings:** $16,384 \times 512 \approx 8,388,608$
- **Position Embeddings (RoPE):** Rotary (0 learnable parameters)
- **Per Transformer Layer:**
  - Self-Attention Projections ($W_Q, W_K, W_V, W_O$): $4 \times (512 \times 512 + 512) \approx 1,050,624$
  - FFN ($W_1, W_2, W_3$ for SwiGLU): $3 \times (512 \times 2048) \approx 3,145,728$
  - Layer / RMS Norms: $2 \times 512 = 1,024$
  - Layer Total: $\approx 4,197,376$ parameters
- **Total for 8 Layers:** $8 \times 4,197,376 \approx 33,579,008$
- **Final Norm & Output Head (tied with embeddings):** Output head tied to embedding matrix or untied ($16,384 \times 512 \approx 8.38\text{M}$).
- **Total Parameter Count:** $\mathbf{\sim 35.4\text{M} \text{ (Tied Head)} \text{ or } \sim 43.8\text{M} \text{ (Untied Head)}}$ — **Perfect fit for Standard Band (25–50M).**

### Hardware Availability & Training Hours
- **Hardware Environment:** `[GPU model / Colab / Kaggle / cloud, VRAM, hours available - fill in]`
- **Compute Budget Allocation:** Compute schedules, FLOP budgets, and epoch timing will be benchmarked on the confirmed hardware profile upon faculty sign-off.
- **Estimated Pretraining Requirements:** Target token budget of ~100M domain tokens requires $\sim 2.1 \times 10^{16}$ FLOPs, comfortably runnable within standard academic cloud GPU quotas.

---

## 7. 16-Week Implementation Timeline

```
Week  1 -  2 : Repository Scaffold, Config System, Document Ingestion & Hashing
Week  3 -  4 : Document-Level Data Splitting, Preprocessing & BPE Tokenizer Training
Week  5 -  6 : Pure PyTorch Transformer Architecture & Forward/Backward Unit Testing
Week  7 -  8 : Phase 1 Pretraining on Curated ML Corpus & Loss Logging
Week  9 - 10 : SFT Dataset Synthesis (Teacher-assisted) & Supervised Fine-Tuning
Week 11 - 12 : RAG Vector Pipeline (`all-MiniLM-L6-v2`) & FAISS Chunk Indexing
Week 13 - 14 : Sandboxed ReAct Agent Layer, Schema Validators & Safe Tool Integrations
Week 15      : Streamlit Interactive UI, End-to-End Smoke & Integration Testing
Week 16      : Final Evaluation Benchmarks, Error Analysis, Model Card & Report Generation
```

### Detailed Milestone Breakdown:
- **Phase 1: Foundations (Weeks 1–4):** Complete project scaffolding, verify licenses, construct `corpus_manifest.json`, execute document-level split (85/7.5/7.5), and train 16k BPE tokenizer with fertility evaluation.
- **Phase 2: Core Model Pretraining (Weeks 5–8):** Implement RoPE, Multi-Head Attention, SwiGLU FFN in pure PyTorch. Log initial checkpoint hash. Pretrain for 5 epochs using Cosine LR warmup.
- **Phase 3: SFT & Instruction Alignment (Weeks 9–10):** Curate validated ML QA pairs and derivation datasets. Fine-tune student model on conversational ReAct formatting tokens (`<|thought|>`, `<|action|>`).
- **Phase 4: Knowledge Retrieval (Weeks 11–12):** Chunk textbook corpus (256 tokens, 32 overlap). Compute embeddings with declared `all-MiniLM-L6-v2`. Build FAISS index.
- **Phase 5: Agentic Tooling & Safety (Weeks 13–14):** Build AST calculator, read-only CSV metadata tool, read-only SQLite tool. Implement strict Pydantic JSON validation and prompt injection defenses.
- **Phase 6: Integration & Defense (Weeks 15–16):** Deploy Streamlit app. Run automated deterministic evaluation scripts. Publish model card, report figures, and final project documentation.

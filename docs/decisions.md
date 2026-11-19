# Architectural Decision Records (ADR)

This log records major architectural decisions, technical justifications, trade-offs, and scheduled architectural migrations.

---

## ADR-001: Decoder-Only Architecture in Plain PyTorch
- **Status:** Accepted
- **Context:** Project requires a custom 25–50M parameter student model for undergraduate ML tutoring. HuggingFace `AutoModel` pretrained weights are prohibited.
- **Decision:** Implement a standard decoder-only Transformer from scratch using PyTorch `torch.nn.Module`. Use Pre-LayerNorm (or RMSNorm) for gradient stability, Rotary Position Embeddings (RoPE) for context flexibility, and SwiGLU activations.
- **Consequences:** Provides full control over forward pass, memory footprint, KV-cache management, and weight initialization reproducibility. Requires manual implementation of causal masking and generation loops.

---

## ADR-002: Custom Domain BPE Tokenizer with Document-Level Splitting
- **Status:** Accepted
- **Context:** General-purpose LLM tokenizers have large vocabularies (32k–128k) with substantial embedding parameter overhead. Furthermore, training a tokenizer on combined train/val/test data leaks vocabulary statistics.
- **Decision:** Train a custom Byte-Pair Encoding (BPE) tokenizer using HuggingFace `tokenizers` library with a vocabulary size of 16,384 tokens exclusively on the training split of our domain corpus. Document-level splitting is performed prior to tokenizer training.
- **Consequences:** Reduces embedding layer parameters to $16,384 \times 512 \approx 8.38\text{M}$ parameters (within the 25–50M budget). Preserves domain fertility for math and ML terminology (e.g., `eigenvalues`, `backpropagation`, `regularization`).

---

## ADR-003: Fixed Seed Initialization and Checkpoint SHA-256 Manifest
- **Status:** Accepted
- **Context:** Rule 2 requires proving that student weights are initialized randomly and never loaded from pretrained checkpoints.
- **Decision:** Fix all random seeds (`torch.manual_seed(42)`, `np.random.seed(42)`, `random.seed(42)`). Save the initial untrained checkpoint (`checkpoint_step_0.pt`) and record its SHA-256 hash along with the full YAML configuration into `artifacts/checkpoints/init_manifest.json`.
- **Consequences:** Eliminates accusations of pretrained weight contamination; enables 100% deterministic reproducibility across runs.

---

## ADR-004: Agent Sandbox and Disallowance of Raw Code Execution
- **Status:** Accepted (Phase 0 Baseline)
- **Context:** Educational assistants often attempt to solve numerical tasks by running generated Python scripts. Unconstrained execution invites security vulnerabilities (RCE, filesystem attacks).
- **Decision:** Prohibit raw code, shell, or raw SQL execution. Support four allowlisted, schema-validated tools:
  1. `retrieval_tool`: Vector similarity search with top-k cutoff.
  2. `calculator_tool`: Strict AST-parsed arithmetic evaluator (`ast.parse`) with math module whitelisting (no `eval()` or `exec()`).
  3. `csv_tool`: Read-only pandas metadata summary (`shape`, `columns`, `head`).
  4. `sql_tool`: Read-only SQLite query tool enforcing `SELECT` statements via regex guardrails.
- **Consequences:** Guarantees agent safety in shared student laboratory environments while delivering computational precision.

> [!WARNING]
> **TODO (Scheduled for Phase 9 & Phase 10 Refactoring):**
> - **Zero-AST Metric Calculation (`calculate_metric`):** In Phase 9, replace the AST-based `calculator_tool` with a specialized, strict numeric JSON schema tool `calculate_metric(metric_name: Literal[...], params: Dict[str, float])` that completely eliminates string expression parsing and AST traversal.
> - **Structured JSON Action Protocol:** In Phase 10, transition the agent layer from free-text ReAct heuristic parsing to a strictly validated structured JSON action protocol with machine-enforced Pydantic grammar schemas and constrained decoding.

---

## ADR-005: Strict Evaluation Protocol and Anti-Leakage Discipline
- **Status:** Accepted
- **Context:** Data contamination between training corpora and evaluation benchmarks invalidates claims of domain capability.
- **Decision:** All source materials are partitioned at the document level before chunking or tokenizing. Evaluation benchmarks (`data/eval/`) remain unseen during pretraining, tokenizer training, and SFT.
- **Consequences:** Zero test leakage. Validates generalization on unseen ML exam questions.

---

## ADR-006: Wikipedia and WikiText-103 Overlap Management
- **Status:** Accepted
- **Context:** WikiText-103 is derived from English Wikipedia Good and Featured articles. Ingesting explicit Wikipedia Machine Learning Category articles (`SRC-DOM-002`) introduces potential lexical, conceptual, and n-gram overlap with the general background anchor (`SRC-GEN-001`).
- **Decision:** Prioritize the domain corpus during data deduplication. In Phase 2 (`src/data/deduplicate.py`), exact paragraph hashing and MinHash Jaccard similarity ($s \ge 0.85$) deduplication will execute across document boundaries before tokenization. Any overlapping passages identified between domain ML articles and general WikiText will be retained within the domain stream and suppressed from the general background stream.
- **Consequences:** Prevents duplicate token inflation during pretraining, avoids skewed loss dynamics on duplicated text, and guarantees that domain-specific terminology retains its dedicated domain attribution.

---

## ADR-007: Pretraining Tokens-per-Parameter Ratio and Data-Constrained Regime Justification
- **Status:** Accepted (Updated Phase 5)
- **Context:** The standard student architecture has 41.95M parameters (or 25.17M for Compact-25M). The active clean unique pretraining token budget is currently ~8.4M to 10.0M unique tokens under strict open-licensing filters.
- **Decision:** Explicitly acknowledge and document that:
  1. **Sub-Compute-Optimal Regime:** The single-pass tokens-per-parameter ratio ($\approx 0.20$ to $0.40$ unique tokens/parameter) and effective multi-epoch ratio ($\approx 0.80$ to $1.60$ tokens/parameter across 4 epochs) are **far below compute-optimal scaling laws** (e.g., Chinchilla's $\approx 20:1$ ratio, which would require 500M–840M tokens).
  2. **Data as the Binding Constraint:** Data volume is the primary binding constraint under our strict academic governance and ethical compliance requirements (prohibiting unverified web dumps, proprietary textbooks without verifiable open licenses, copyrighted papers, or synthetic LLM padding).
  3. **Epoch Selection by Validation Curve:** Rather than enforcing an arbitrary static epoch count or extrapolating compute-optimal scaling, the pretraining epoch count and stopping point are **chosen empirically by monitoring held-out validation loss curves** in real time. Training utilizes early stopping (`patience=5`, `min_delta=0.005`) and adaptive learning rate reduction on plateau (`factor=0.5`, `patience=2`) to capture peak generalization before any empirical overfitting manifests.
- **Technical Justification:** In compact domain-specific pedagogical modeling (25M–42M parameters), repeated exposures to mathematically dense derivations, formal proofs, and code examples allow the model to acquire syntactic fluency and structured reasoning. Weight decay ($0.1$) and dropout ($0.1$) regularize the network against parameter memorization while validation tracking prevents over-training.

---

## ADR-008: Root Mean Square Layer Normalization (RMSNorm) Selection
- **Status:** Accepted
- **Context:** Transformer architectures require feature normalization across hidden states to stabilize forward activations and backward gradient flow. Standard LayerNorm computes both the mean $\mu$ and the variance $\sigma^2$, performing mean-centering followed by scaling.
- **Decision:** Use Root Mean Square Layer Normalization (RMSNorm) with $\epsilon = 1.0\times 10^{-5}$ across all pre-norm decoder blocks and the final pre-head normalization layer.
- **Technical Justification:** Standard LayerNorm enforces shift-invariance (via mean subtraction) and scaling-invariance (via standard deviation scaling). Research (Zhang & Sennrich, NeurIPS 2019) demonstrated that the shift-invariance property is dispensable for Transformer convergence; the scaling property alone provides the regularization needed for stable gradient propagation. By calculating $\text{RMS}(x) = \sqrt{\frac{1}{d}\sum_{i=1}^d x_i^2 + \epsilon}$ and omitting mean subtraction, RMSNorm reduces computational FLOPs and memory access latency by 15–20% per normalization step, providing superior training throughput on constrained academic hardware without any degradation in perplexity or task performance compared to standard LayerNorm. This choice matches modern open foundation models (LLaMA 3, Mistral, Gemma).

---

## ADR-009: Vocabulary Size Staging and SwiGLU Intermediate Dimension ($d_{\text{ff}}=2048$)
- **Status:** Accepted
- **Context:** Core model parameter budgeting requires fixing embedding matrix dimensions and feed-forward non-linear projection dimensions.
- **Decision:**
  1. **Provisional Vocabulary Size ($V = 16,384$):** The vocabulary size is set to 16,384 based on the initial Phase 3 byte-level BPE benchmark. This vocabulary size is **provisional** until the final full-corpus tokenization is selected across the entire ingested dataset (which may re-evaluate between 16k and 24k).
  2. **Deliberate SwiGLU Dimension Choice ($d_{\text{ff}} = 2048 = 4 \times d_{\text{model}}$):** Standard SwiGLU implementations often scale FFN intermediate dimension to $\frac{8}{3} d_{\text{model}} \approx 1365$ to maintain parameter parity with standard 2-matrix FFNs ($4 d_{\text{model}}$). In this project, $d_{\text{ff}} = 2048$ was deliberately chosen instead.
- **Technical Justification:**
  - In a compact domain model ($d_{\text{model}} = 512, N_{\text{layers}} = 8$), retaining $d_{\text{ff}} = 2048$ provides three projection matrices per block ($W_{\text{gate}}, W_{\text{up}}, W_{\text{down}} \in \mathbb{R}^{512 \times 2048}$), giving each decoder block higher non-linear representational capacity for mathematical reasoning and code syntax.
  - Even with $d_{\text{ff}} = 2048$, the tied-embedding model total parameter count is exactly **41.95M parameters**, which comfortably and strictly falls within the target Standard Band (25M–50M). If parameter compression is needed later, $d_{\text{ff}}$ can be adjusted, but $2048$ is the deliberate baseline.

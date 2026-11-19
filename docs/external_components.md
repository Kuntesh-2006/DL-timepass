# Declared External Components Registry

In strict adherence to **Rule 2, Rule 3, and Rule 4**, this document explicitly declares all external models, pretrained weights, third-party systems, and compute resources permitted in this project.

---

## 🚫 Negative Guarantee: Student Model Isolation

- **Student Model Weights:** The student model (`compact-domain-llm-35m`) contains **ZERO pretrained weights**.
- **Implementation:** Built strictly from scratch using basic `torch.nn.Module` primitives (Linear, LayerNorm/RMSNorm, Embedding, Dropout, functional activations).
- **Initialization:** Deterministically initialized with seed `42` using Xavier/Kaiming uniform distributions.
- **Auditability:** The model architecture configuration, initialization seed, and the SHA-256 cryptographic checksum of the initial random checkpoint (`checkpoint_step_0.pt`) are logged immutably before any training step begins.

---

## 1. Declared Teacher Model (Synthetic Data Generation Only)

External generative models are restricted **exclusively** to the offline synthesis of candidate training data (instruction-tuning question-answer pairs, derivation walkthroughs, and error-correction examples).

> [!IMPORTANT]
> **Status: PROPOSED, PENDING FACULTY APPROVAL**  
> Candidate data generation cannot be merged into training manifests until explicit faculty/guide approval is logged.

| Attribute | Specification |
| :--- | :--- |
| **Model Name** | `Meta-Llama-3-70B-Instruct` |
| **Approval Status** | **PROPOSED, PENDING FACULTY APPROVAL** |
| **Provider / Host** | Meta / Together AI / Self-hosted Ollama |
| **Declared Purpose** | Generate candidate SFT pairs, diagnostic MCQs, and synthetic derivation steps |
| **Prompt Versioning** | Tracked in `data/manifests/teacher_prompts_v1.json` |
| **Validation Pipeline** | 100% of candidate outputs undergo algorithmic heuristic filtering (regex, length, grammar) and human verification sample checks before inclusion in `data/processed/sft_train.jsonl` |
| **Provenance Logging** | Every generated sample stores metadata: `{"generator": "Meta-Llama-3-70B-Instruct", "prompt_version": "v1.2", "timestamp": "...", "validator": "heuristic_v1"}` |
| **License Compliance** | Meta Llama 3 Community License Agreement (Research & Academic Use compliant) |

---

## 2. Declared Sentence-Embedding Model (Retrieval Index Only)

For dense vector retrieval within the educational RAG system, a declared compact embedding model is utilized.

| Attribute | Specification |
| :--- | :--- |
| **Model Name** | `sentence-transformers/all-MiniLM-L6-v2` |
| **Model Parameters** | ~22.7 Million parameters |
| **Embedding Dimension** | 384 dimensions |
| **Maximum Sequence Length** | 256 tokens |
| **Declared Purpose** | Compute offline chunk embeddings for the course textbook/lecture index (`artifacts/vector_index/`) |
| **Execution Sandbox** | Purely feature extraction / vector inference; weights are frozen and never updated |
| **License Compliance** | Apache License 2.0 |

---

## 2.1 Declared Cross-Encoder Reranker Model (RAG Reranking Only)

For optional passage reranking in Phase 8 RAG evaluations, a declared compact cross-encoder is utilized.

| Attribute | Specification |
| :--- | :--- |
| **Model Name** | `cross-encoder/ms-marco-MiniLM-L-6-v2` |
| **Model Parameters** | ~22.7 Million parameters |
| **Declared Purpose** | Compute offline query-passage relevance scores for top candidate reranking |
| **Execution Sandbox** | Purely feature inference; switchable by config (`cross_encoder`, `lightweight`, or `none`) |
| **License Compliance** | Apache License 2.0 |

---

## 3. Hardware Environment & Compute Budget

- **Target Compute Specification:**
  - **Hardware Allocation:** [my hardware]
  - **Batch Size & Precision:** Configurable based on final hardware allocation (default: FP16, batch size 32, gradient accumulation 4)
  - **Parameter Band:** Strictly standard band 25–50M parameters (~42.2M parameters)

---

## Verification Checklist

- [x] Student model has zero pretrained parameters.
- [x] Teacher model status marked: **PROPOSED, PENDING FACULTY APPROVAL**.
- [x] Teacher model is used exclusively for candidate data generation, never in the student runtime.
- [x] Sentence-embedding model is declared and restricted to the retrieval pipeline.
- [x] Hardware compute plan placeholder added: `[fill in]`.
- [x] Initial student checkpoint SHA-256 is tracked in `artifacts/checkpoints/init_manifest.json`.

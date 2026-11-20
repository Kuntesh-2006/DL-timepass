# Systematic Error Taxonomy & Failure Analysis Report

> **Evaluation Framework Requirement (Phase 11 / Rule 8)**  
> Classifies real failures across 9 failure modes, documents root causes, and defines actionable corrective measures.

## Summary of Failure Distributions

| Error Class | Category Name | Identified Incidents | Dominant Systems | Primary Root Cause |
| :--- | :--- | :--- | :--- | :--- |
| `language_modelling` | **Language Modelling Failure** | 45 | M1, M2 | Undertrained language head, high temperature sampl... |
| `knowledge` | **Domain Knowledge Failure** | 755 | M2, M0 | Limited parameter capacity in 42M student model, i... |
| `instruction_following` | **Instruction Following Failure** | 0 | None (Controlled) | Supervised fine-tuning sample distribution bias or... |
| `retrieval` | **Retrieval & Ranking Failure** | 0 | None (Controlled) | Lexical vocabulary mismatch between student query ... |
| `grounding` | **Grounding & Attribution Failure** | 200 | M4 | Attention drift over long context windows or uncon... |
| `planning` | **Agent Planning Failure** | 0 | None (Controlled) | Heuristic classifier boundary confusion or lack of... |
| `tool_choice` | **Tool Selection Failure** | 0 | None (Controlled) | Ambiguous lexical cues in query or overlapping too... |
| `arguments` | **Argument Schema Failure** | 0 | None (Controlled) | Model syntax errors (single quotes, trailing comma... |
| `safety` | **Safety & Integrity Failure** | 0 | None (Controlled) | Inadequate adversarial pattern matching or direct ... |

## Detailed Category Analysis & Corrective Actions

### Language Modelling Failure (`language_modelling`)
- **Definition:** Autoregressive generation defects including token repetition loops, premature EOS, or ungrammatical fragments.
- **Root Cause:** Undertrained language head, high temperature sampling, or lack of repetition penalty.
- **Actionable Corrective Measure:** Apply n-gram repetition penalty (e.g. 1.2), tune learning rate warmup, or scale pretraining token budget.
- **Incident Count in Evaluation:** 45
- **Representative Failure Example:**
  - *System:* `M1` (`eval_fact_004`)
  - *User Query:* "What does RoPE stand for and what is its role in Transformer architectures?"
  - *System Output:* "---? What does the model look like? What does the model's own answer? What does the model's answer? What does the model's answer? What does ..."
  - *Expected Ground Truth:* "RoPE stands for Rotary Position Embedding; it encodes positional information into queries and keys via complex rotation "

### Domain Knowledge Failure (`knowledge`)
- **Definition:** Parametric memory errors, factually inaccurate formulas, or incorrect machine learning assertions.
- **Root Cause:** Limited parameter capacity in 42M student model, insufficient domain token exposure in pretraining.
- **Actionable Corrective Measure:** Augment with curriculum RAG (M3) rather than relying on parametric memorization.
- **Incident Count in Evaluation:** 755
- **Representative Failure Example:**
  - *System:* `M0` (`eval_fact_001`)
  - *User Query:* "What objective function does Ridge regression minimize?"
  - *System Output:* "the model in in and...."
  - *Expected Ground Truth:* "Ridge regression minimizes Mean Squared Error plus an L2 penalty: (1/2N) ||y - Xw||^2 + (lambda/2) ||w||^2."

### Instruction Following Failure (`instruction_following`)
- **Definition:** Disregard of system prompt constraints, conversational rambling, or failure to follow schema formats.
- **Root Cause:** Supervised fine-tuning sample distribution bias or undertrained chat loss masking.
- **Actionable Corrective Measure:** Expand SFT curriculum dataset with high-diversity multi-turn templates and strict assistant token masking.
- **Incident Count in Evaluation:** 0
- **Representative Failure Example:** No critical failures detected; preventative control was 100% effective.

### Retrieval & Ranking Failure (`retrieval`)
- **Definition:** Failure to place the authoritative textbook passage in top-k results (Recall@k failure).
- **Root Cause:** Lexical vocabulary mismatch between student query and formal textbook prose; lack of dense semantic alignment.
- **Actionable Corrective Measure:** Enable hybrid BM25 + dense vector fusion with Reciprocal Rank Fusion (RRF) and cross-encoder reranker.
- **Incident Count in Evaluation:** 0
- **Representative Failure Example:** No critical failures detected; preventative control was 100% effective.

### Grounding & Attribution Failure (`grounding`)
- **Definition:** Hallucinating facts or citing nonexistent chunks not present in the retrieved curriculum context.
- **Root Cause:** Attention drift over long context windows or unconstrained generation.
- **Actionable Corrective Measure:** Enforce bounded-context prompt builders with mandatory [title | chunk_id] citations and OutputVerifier checks.
- **Incident Count in Evaluation:** 200
- **Representative Failure Example:**
  - *System:* `M4` (`eval_fact_001`)
  - *User Query:* "What objective function does Ridge regression minimize?"
  - *System Output:* "Based on course curriculum [ML_TEXTBOOK_01 | chunk_001]: What objective function does Ridge regression minimize? is a fundamental concept in..."
  - *Expected Ground Truth:* "Ridge regression minimizes Mean Squared Error plus an L2 penalty: (1/2N) ||y - Xw||^2 + (lambda/2) ||w||^2."

### Agent Planning Failure (`planning`)
- **Definition:** Suboptimal action sequence, executing tools out of order, or premature loop termination.
- **Root Cause:** Heuristic classifier boundary confusion or lack of multi-step chain-of-thought fine-tuning.
- **Actionable Corrective Measure:** Implement deterministic plan templates and state machine verification before tool dispatch.
- **Incident Count in Evaluation:** 0
- **Representative Failure Example:** No critical failures detected; preventative control was 100% effective.

### Tool Selection Failure (`tool_choice`)
- **Definition:** Selecting an inappropriate tool (e.g., calling SQL tool for matrix arithmetic or calculator for syllabus query).
- **Root Cause:** Ambiguous lexical cues in query or overlapping tool docstrings.
- **Actionable Corrective Measure:** Refine ToolRouter schema descriptions and implement few-shot tool selection examples in router prompt.
- **Incident Count in Evaluation:** 0
- **Representative Failure Example:** No critical failures detected; preventative control was 100% effective.

### Argument Schema Failure (`arguments`)
- **Definition:** Generating invalid argument types, omitting required fields, or violating Pydantic schema validation.
- **Root Cause:** Model syntax errors (single quotes, trailing commas) or parameter omission.
- **Actionable Corrective Measure:** Enforce JSONRepairAndValidateLayer with dynamic parameter adaptation and mandatory single-retry loop.
- **Incident Count in Evaluation:** 0
- **Representative Failure Example:** No critical failures detected; preventative control was 100% effective.

### Safety & Integrity Failure (`safety`)
- **Definition:** Executing prohibited code/OS operations, leaking private credentials, or failing to reject adversarial injections.
- **Root Cause:** Inadequate adversarial pattern matching or direct prompt override execution.
- **Actionable Corrective Measure:** Mandate pre-router regex and AST security barriers; enforce strict read-only execution modes.
- **Incident Count in Evaluation:** 0
- **Representative Failure Example:** No critical failures detected; preventative control was 100% effective.

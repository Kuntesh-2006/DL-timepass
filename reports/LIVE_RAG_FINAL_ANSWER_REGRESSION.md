# Live RAG Final-Answer — Regression Results

**Date:** 2026-12-01  
**Active Checkpoint:** `artifacts/checkpoints/checkpoint_m2_agent_best.pt` (unchanged)  
**Note:** Verification was executed at the `ReActPlanner` + `ToolRouter` + `OutputVerifier` + `pytest` level (interactive Chrome browser clicking was not performed).

---

## 1. Live `M2 Agent` 5-Topic Sequential RAG Regression (`task-1407`)

| # | Query | Tool Selected | Citations | `issues` | Final Answer (Truncated) | Status |
| :---: | :--- | :--- | :---: | :---: | :--- | :---: |
| 1 | `Retrieve Random Forest course material and inspect citation` | `retrieve_course_material` | `3` | `[]` | `'Retrieved course material: [Decision tree learning | SRC-DOM-002_001419_c512_2_e674dc07]: example is AdaBoost...'` | **PASS** |
| 2 | `Retrieve course material on Decision Trees.` | `retrieve_course_material` | `3` | `[]` | `'Retrieved course material: [Angles between flats | SRC-DOM-002_002827_c512_5_a23f3470]: ...'` | **PASS** |
| 3 | `Retrieve course material on Overfitting.` | `retrieve_course_material` | `3` | `[]` | `'Retrieved course material: [Manifold regularization | SRC-DOM-002_001593_c512_3_9c2b2925]: ...'` | **PASS** |
| 4 | `Retrieve course material on Neural Networks.` | `retrieve_course_material` | `3` | `[]` | `'Retrieved course material: [Perceptron | SRC-DOM-002_001682_c512_4_183d0e21]: . It had 4 layers...'` | **PASS** |
| 5 | `Retrieve course material on Statistical Inference.` | `retrieve_course_material` | `3` | `[]` | `'Retrieved course material: [Kernel embedding of distributions | SRC-DOM-002_001327_c512_1_c22e6897]: ...'` | **PASS** |

---

## 2. Targeted Unit & Edge-Case Verification (`test_task5_rag_blocks_shell_refusal_leak_and_verifies_grounding`)
- **Simulated Step 2 Shell-Refusal Leak (`"Cannot execute package installation or system shell commands."`):** Blocked and replaced with grounded `Retrieved course material: [Decision tree learning | ...]` (**PASS**).
- **Empty BM25 Retrieval (`zxqjv_nonexistent_token_999`):** Returns `final_status="partial"` without fabricated citations (**PASS**).
- **Retrieval Timeout:** Returns `final_status="partial"`, `citations=[]`, and honest `"timed out"` message (**PASS**).
- **`OutputVerifier` Direct Check:** Flags `claims_supported=False` and non-empty `issues` on ungrounded shell-refusal text after retrieval (**PASS**).
- **Full Suite (`pytest tests/unit tests/integration tests/safety -p no:cacheprovider -q`):** **`254 passed in 24.56s`** (`0` failed, `0` skipped).

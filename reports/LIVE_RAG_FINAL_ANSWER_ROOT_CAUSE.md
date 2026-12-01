# Live RAG Final-Answer Bug — Root-Cause Analysis

**Date:** 2026-12-01  
**Active Checkpoint:** `artifacts/checkpoints/checkpoint_m2_agent_best.pt` (unchanged)  
**Affected Files:** `src/agent/planner.py`, `src/agent/verifier.py`, `src/app/streamlit_app.py`

---

## 1. Root Cause of Unrelated Final Answer After Successful Retrieval
- **Observed Live Behavior:** On `"Retrieve Random Forest course material and inspect citation"`, Step 1 (`retrieve_course_material`) succeeded and returned `3` real chunks (`Decision tree learning | SRC-DOM-002_001419_c512_2_e674dc07`, `Data stream mining | SRC-DOM-006_006058_c512_1_e0051b11`, `Gradient boosting | SRC-DOM-002_001705_c512_7_c01cb3a0`), but on Step 2 `M2 Agent` emitted `final_answer` (or `refuse`) with `"Cannot execute package installation or system shell commands."`.
- **Why It Propagated to the UI:**
  1. `ReActPlanner.run()` (`src/agent/planner.py`) had grounding checks for `calculate_metric` and `query_course_db`, but did **not** verify that `final_answer` (or `refuse`) after a successful `retrieve_course_material` call actually grounded in `state.retrieved_sources`.
  2. `OutputVerifier.verify()` (`src/agent/verifier.py`) checked arithmetic, explicit `[title | chunk_id]` citations, and formulas, but did **not** flag an unrelated shell-command refusal or 0-overlap `final_answer` after successful retrieval—returning `issues=[]`, which caused `streamlit_app.py` to display `"Verification: Output verified against tool observations (0 issues)."`

---

## 2. Targeted Fixes Applied
1. **Retrieval Final-Answer & Refusal Grounding (`src/agent/planner.py`):**
   - When `retrieve_course_material` / `retrieval_tool` succeeded (`len(state.retrieved_sources) > 0`), any Step 2 `refuse` action OR any `final_answer` containing policy/shell refusal cues (`cannot execute`, `package installation`, `shell commands`, `cannot fulfill`, `cannot answer`) or `0` content-word overlap with the retrieved passages is replaced via `_synthesize_from_history(ret_recs)` with the actual retrieved passages, titles, and chunk IDs.
2. **Verifier Retrieval-Grounding Check (`src/agent/verifier.py`):**
   - Added Step 5 in `OutputVerifier.verify()` to flag `claims_supported = False` with an explicit issue if `final_answer` after successful retrieval contains unrelated shell/package refusal text or has `0` overlap with retrieved passages.
3. **Streamlit Partial Verification Label (`src/app/streamlit_app.py`):**
   - Updated the badge when `status == "partial"` and `ver_ok` is `True` to display `"ℹ️ Partial result: Grounded in tool observations; review citations/details."` rather than claiming full verification.

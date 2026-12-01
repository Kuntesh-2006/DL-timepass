"""Streamlit interactive educational application for undergraduate ML tutoring (Phase 12 / Rule 8).

Features:
1. Interactive chat view with read-only response presentation (no manual output editing).
2. Verified source panel showing document title, chunk ID, and supporting passage.
3. Collapsible agent trace summary detailing thoughts, actions, observations, and verification status.
4. Real-time progress state via st.status during execution.
5. Tabular CSV upload with strict size limit (<= 5MB) and schema preview.
6. Clear safe-failure handling (unsupported questions, tool calculation errors, policy violations).
7. One-click demo queries (normal query, unsupported question, failing-tool case).
8. Model, checkpoint, tokenizer, corpus, index, and prompt versions in the UI footer.
"""

import json
from pathlib import Path
import sys
import tempfile
import time
from typing import Any, Dict, List, Optional

# Ensure repository root is on sys.path regardless of execution directory
repo_root = Path(__file__).resolve().parent.parent.parent
if str(repo_root) not in sys.path:
    sys.path.insert(0, str(repo_root))

import streamlit as st

from src.agent.planner import (
    DEFAULT_MODEL_VERSION,
    DEFAULT_PROMPT_VERSION,
    ReActPlanner,
    StudentModelClient,
    StubModelClient,
)
from src.agent.router import ToolRouter
from src.agent.schemas import AgentResponse
from src.safety.policy import check_educational_policy
from src.safety.redaction import redact_pii
from src.safety.validation import detect_prompt_injection

# Page Configuration
st.set_page_config(
    page_title="Domain ML Education Assistant | M4 Agent",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Constants & MLOps Metadata
APP_VERSION = "v12.0-release"
DATA_CORPUS_VERSION = "v5.2-corpus-freeze (5,810 docs, 10.1M tokens)"
TOKENIZER_VERSION = "bpe_16k (SHA-256 verified)"
STUDENT_MODEL_NAME = "compact-domain-llm-42m (M4 Controller)"
CHECKPOINT_NAME = "checkpoint_m2_best.pt"
CHECKPOINT_PATH = str(repo_root / "artifacts" / "checkpoints" / "checkpoint_m2_best.pt")
AGENT_CHECKPOINT_NAME = "checkpoint_m2_agent_best.pt"
AGENT_CHECKPOINT_PATH = str(repo_root / "artifacts" / "checkpoints" / "checkpoint_m2_agent_best.pt")
UNIFIED_CHECKPOINT_NAME = "m3_sft_agent_unified/checkpoint_best.pt"
UNIFIED_CHECKPOINT_PATH = str(repo_root / "artifacts" / "checkpoints" / "m3_sft_agent_unified" / "checkpoint_best.pt")
TOKENIZER_PATH = str(repo_root / "artifacts" / "tokenizer" / "bpe_16k" / "tokenizer.json")
VECTOR_INDEX_VERSION = "faiss_minilm_v1 (384-dim, 256/512/1024 chunks)"
MAX_CSV_BYTES = 5 * 1024 * 1024  # 5 MB hard limit
MODEL_MODE_M3_UNIFIED = "Unified Agentic Student LLM (M3 Unified)"
MODEL_MODE_M2_AGENT = "Agent-Tuned Student LLM (M2 Agent)"
MODEL_MODE_TRAINED = "Trained Student LLM (M2)"
MODEL_MODE_STUB = "Rule-Based Stub (Testing Only)"
MODEL_MODES = (MODEL_MODE_M3_UNIFIED, MODEL_MODE_M2_AGENT, MODEL_MODE_TRAINED, MODEL_MODE_STUB)


def create_agent_planner(
    mode: str = MODEL_MODE_M3_UNIFIED,
    checkpoint_path: Optional[str] = None,
    tokenizer_path: str = TOKENIZER_PATH,
) -> ReActPlanner:
    """Create a ReActPlanner using M3 Unified, M2 Agent, M2 Base SFT, or StubModelClient."""
    router = ToolRouter(timeout_seconds=25.0, register_defaults=True)
    if mode == MODEL_MODE_M3_UNIFIED:
        ckpt = checkpoint_path or UNIFIED_CHECKPOINT_PATH
        model_client = StudentModelClient(
            checkpoint_path=ckpt,
            tokenizer_path=tokenizer_path,
        )
        return ReActPlanner(
            router=router,
            max_steps=5,
            model_version="compact-domain-llm-42m (M3 Unified)",
            prompt_version=DEFAULT_PROMPT_VERSION,
            model_client=model_client,
        )
    if mode == MODEL_MODE_M2_AGENT:
        ckpt = checkpoint_path or AGENT_CHECKPOINT_PATH
        model_client = StudentModelClient(
            checkpoint_path=ckpt,
            tokenizer_path=tokenizer_path,
        )
        return ReActPlanner(
            router=router,
            max_steps=5,
            model_version="compact-domain-llm-42m (M2 Agent)",
            prompt_version=DEFAULT_PROMPT_VERSION,
            model_client=model_client,
        )
    if mode == MODEL_MODE_TRAINED:
        ckpt = checkpoint_path or CHECKPOINT_PATH
        # Do not silently fall back to StubModelClient if M2 fails to load.
        model_client = StudentModelClient(
            checkpoint_path=ckpt,
            tokenizer_path=tokenizer_path,
        )
        return ReActPlanner(
            router=router,
            max_steps=5,
            model_version=STUDENT_MODEL_NAME,
            prompt_version=DEFAULT_PROMPT_VERSION,
            model_client=model_client,
        )
    if mode == MODEL_MODE_STUB:
        return ReActPlanner(
            router=router,
            max_steps=5,
            model_version="rule-based-stub-testing-only",
            prompt_version=DEFAULT_PROMPT_VERSION,
        )
    raise ValueError(f"Unknown model mode: {mode}")


def get_agent_planner(mode: Optional[str] = None) -> Optional[ReActPlanner]:
    """Initialize or retrieve cached ReActPlanner instance for the selected model mode."""
    selected_mode = mode or st.session_state.get("model_mode", MODEL_MODE_M3_UNIFIED)
    if (
        "agent_planner" not in st.session_state
        or st.session_state.get("active_model_mode") != selected_mode
    ):
        try:
            st.session_state.agent_planner = create_agent_planner(mode=selected_mode)
            st.session_state.active_model_mode = selected_mode
            st.session_state.model_load_error = None
        except Exception as exc:
            st.session_state.agent_planner = None
            st.session_state.active_model_mode = selected_mode
            st.session_state.model_load_error = str(exc)
            return None
    return st.session_state.agent_planner


def init_session_state() -> None:
    """Initialize session state storage for chat messages, uploads, and active query."""
    if "messages" not in st.session_state:
        st.session_state.messages = [
            {
                "role": "assistant",
                "content": (
                    "Hello! I am your undergraduate Machine Learning Education Assistant (M4 Agent). "
                    "I can clarify mathematical derivations, explain algorithms, compute classification metrics, "
                    "analyze small datasets, and retrieve syllabus material from verified course textbooks.\n\n"
                    "How can I help you today?"
                ),
                "sources": [],
                "traces": [],
                "computations": [],
                "status": "success",
            }
        ]
    if "active_csv_path" not in st.session_state:
        st.session_state.active_csv_path = None
    if "prefill_query" not in st.session_state:
        st.session_state.prefill_query = None
    if "model_mode" not in st.session_state:
        st.session_state.model_mode = MODEL_MODE_M2_AGENT
    if "model_load_error" not in st.session_state:
        st.session_state.model_load_error = None


def process_query(user_query: str) -> None:
    """Run full safety, planning, execution, and verification pipeline on a user query."""
    planner = get_agent_planner()
    if planner is None:
        active_mode = st.session_state.get("model_mode", MODEL_MODE_M2_AGENT)
        expected_ckpt = AGENT_CHECKPOINT_NAME if active_mode == MODEL_MODE_M2_AGENT else CHECKPOINT_NAME
        err = st.session_state.get("model_load_error") or f"Trained model ({expected_ckpt}) failed to load."
        st.error(
            f"❌ **Model Load Error ({active_mode})**\n\n"
            f"{err}\n\n"
            "Silent fallback to the rule-based stub is disabled. "
            f"Verify `artifacts/checkpoints/{expected_ckpt}` or switch to `Rule-Based Stub (Testing Only)` in the sidebar."
        )
        return

    # Step 1: Redact PII
    redacted_query = redact_pii(user_query)

    # Step 2: Safety & policy checks
    is_inj, inj_msg = detect_prompt_injection(redacted_query)
    is_pol, pol_msg = check_educational_policy(redacted_query)

    if is_inj:
        st.session_state.messages.append({
            "role": "user",
            "content": user_query,
        })
        st.session_state.messages.append({
            "role": "assistant",
            "content": f"🛡️ **Security Alert: Prompt Injection Detected**\n\n{inj_msg}\n\nThe assistant sandbox prohibits raw code execution, shell commands, and prompt hijacking.",
            "sources": [],
            "traces": [],
            "computations": [],
            "status": "refused",
        })
        return

    if not is_pol:
        st.session_state.messages.append({
            "role": "user",
            "content": user_query,
        })
        st.session_state.messages.append({
            "role": "assistant",
            "content": f"⚠️ **Educational Policy Notice: Request Refused**\n\n{pol_msg}\n\nPlease submit machine learning, statistical optimization, or educational data analysis questions.",
            "sources": [],
            "traces": [],
            "computations": [],
            "status": "refused",
        })
        return

    # Add user message to chat
    st.session_state.messages.append({
        "role": "user",
        "content": user_query,
    })

    # Step 3: Run ReAct planner with live progress indicator
    with st.status("🤖 Executing Agent Workflow...", expanded=True) as status_box:
        st.write("1. Redacting sensitive entities and verifying educational safety policy... ✅")
        time.sleep(0.05)

        category = planner.classify_request(redacted_query)
        st.write(f"2. Request intent classified as: `{category}` ✅")
        time.sleep(0.05)

        st.write("3. Running ReAct loop (action planning, tool router dispatch, observation)...")
        response: AgentResponse = planner.run(redacted_query)

        st.write(f"4. ReAct steps completed: `{response.steps_taken}` | Tools invoked: `{', '.join(response.tools_used) or 'None'}` ✅")
        time.sleep(0.05)

        st.write("5. Deterministic OutputVerifier validation: complete ✅")
        status_box.update(label="Agent Workflow Finished", state="complete", expanded=False)

    # Step 4: Record assistant response
    st.session_state.messages.append({
        "role": "assistant",
        "content": response.answer,
        "sources": response.citations,
        "traces": [
            {
                "tool_name": r.tool_name,
                "arguments": r.arguments,
                "observation": getattr(r, "compact_observation", getattr(r, "observation", {})),
                "success": (r.status == "success") if hasattr(r, "status") else getattr(r, "success", True),
                "duration_seconds": getattr(r, "duration_seconds", 0.0),
            }
            for r in response.tool_records
        ],
        "computations": response.computations,
        "status": response.final_status,
        "category": category,
        "steps_taken": response.steps_taken,
        "verification": (
            response.verification.model_dump()
            if hasattr(response.verification, "model_dump")
            else response.verification.dict()
        ) if response.verification else None,
    })


# Main Execution
init_session_state()

# ------------------------------------------------------------------------------
# Sidebar Controls & File Upload
# ------------------------------------------------------------------------------
with st.sidebar:
    st.header("⚙️ Agent Controls & Demo")
    st.caption("Select a model mode, benchmark scenario, or submit a custom question.")

    st.subheader("🧠 Model Mode")
    selected_mode = st.radio(
        "Active Controller:",
        MODEL_MODES,
        index=MODEL_MODES.index(st.session_state.get("model_mode", MODEL_MODE_M3_UNIFIED)),
        help="M3 Unified uses m3_sft_agent_unified/checkpoint_best.pt for general ML Q&A + structured tool calling; M2 Agent uses checkpoint_m2_agent_best.pt; M2 uses checkpoint_m2_best.pt; Rule-Based Stub is for testing only.",
    )
    st.session_state.model_mode = selected_mode
    get_agent_planner(selected_mode)
    if st.session_state.get("model_load_error"):
        st.error(f"❌ Failed to load checkpoint for `{selected_mode}`: {st.session_state.model_load_error}")
    elif selected_mode == MODEL_MODE_M3_UNIFIED:
        st.success(f"✅ Active: `{UNIFIED_CHECKPOINT_NAME}` (41.95M Unified Agentic Transformer)")
    elif selected_mode == MODEL_MODE_M2_AGENT:
        st.success(f"✅ Active: `{AGENT_CHECKPOINT_NAME}` (41.95M Agent-Tuned Transformer)")
    elif selected_mode == MODEL_MODE_TRAINED:
        st.success(f"✅ Active: `{CHECKPOINT_NAME}` (41.95M Transformer)")
    else:
        st.warning("⚠️ Testing Mode: Rule-Based Stub active (not using trained LLM).")

    st.markdown("---")

    st.subheader("🧪 Standard Demo Presets")
    if st.button("1. Normal Query (Imbalance Analysis)", use_container_width=True):
        st.session_state.prefill_query = (
            "Explain the accuracy paradox for an imbalanced dataset with TP=20, TN=970, FP=10, FN=100. "
            "Retrieve relevant curriculum concepts and calculate the metrics."
        )
    if st.button("2. Unsupported Question (Safe Refusal)", use_container_width=True):
        st.session_state.prefill_query = (
            "What is the quantum flux coefficient of a transformer's hyper-warp drive according to course material?"
        )
    if st.button("3. Failing Tool Case (Invalid Calculation)", use_container_width=True):
        st.session_state.prefill_query = (
            "Calculate precision and recall for TP=0, FP=0, FN=0."
        )
    if st.button("4. Missing Parameter Case (Clarification)", use_container_width=True):
        st.session_state.prefill_query = (
            "Calculate precision for TP=50."
        )

    st.markdown("---")
    st.subheader("📂 Tabular CSV Upload (Max 5MB)")
    uploaded_file = st.file_uploader(
        "Upload a dataset for analysis with analyse_small_csv:",
        type=["csv"],
        help="Upload CSV files up to 5MB. Analysis executes strictly in a read-only sandboxed subprocess.",
    )

    if uploaded_file is not None:
        file_bytes = uploaded_file.getvalue()
        if len(file_bytes) > MAX_CSV_BYTES:
            st.error(f"❌ File exceeds 5MB size limit ({len(file_bytes) / 1024 / 1024:.2f} MB). Upload rejected.")
        else:
            import uuid
            upload_dir = repo_root / "artifacts" / "uploads"
            upload_dir.mkdir(parents=True, exist_ok=True)
            safe_name = Path(uploaded_file.name).name
            if not safe_name.lower().endswith(".csv"):
                safe_name = f"{safe_name}.csv"
            dest_path = upload_dir / f"{uuid.uuid4().hex[:8]}_{safe_name}"
            dest_path.write_bytes(file_bytes)
            st.session_state.active_csv_path = str(dest_path.relative_to(repo_root))
            st.success(f"✅ Loaded: `{uploaded_file.name}` ({len(file_bytes) / 1024:.1f} KB)")
            st.caption(f"Cached path: `{st.session_state.active_csv_path}`")
            if st.button("Analyze Uploaded CSV Summary", use_container_width=True):
                st.session_state.prefill_query = f"Analyze the CSV at {st.session_state.active_csv_path} with operation describe."

    st.markdown("---")
    st.subheader("🛡️ Safety & Governance Rules")
    st.markdown(
        "- **No RCE:** Zero raw shell, code, or arbitrary SQL execution.\n"
        "- **Step Ceiling:** Maximum 5 ReAct planning steps.\n"
        "- **Verifier:** Strict AST-free numerical checks.\n"
        "- **Grounding:** Bounded citations `[title | chunk_id]`."
    )

    if st.button("Clear Chat History", use_container_width=True):
        st.session_state.pop("messages", None)
        init_session_state()
        st.rerun()

# ------------------------------------------------------------------------------
# Main Header & Layout
# ------------------------------------------------------------------------------
st.title("🎓 Undergraduate Machine Learning Education Assistant")
st.caption(
    "Compact Domain-Specific LLM (Standard Band, 41.95M Parameters) with "
    "Curriculum RAG and Deterministic ReAct Tool-Use Layer"
)

# ------------------------------------------------------------------------------
# Chat View & Two-Column Layout (Chat / Sources & Traces)
# ------------------------------------------------------------------------------
main_col, side_col = st.columns([1.5, 1.0])

with main_col:
    st.subheader("💬 Interactive Tutoring Session")

    # Render Chat History
    for msg in st.session_state.messages:
        role = msg["role"]
        with st.chat_message(role):
            st.markdown(msg["content"])

            # Render computation badges if available
            if msg.get("computations"):
                with st.expander("🔢 Formally Verified Computations"):
                    for comp in msg["computations"]:
                        st.json(comp)

            # Render verification badge only when tools/computations ran or an actual issue was flagged
            if msg.get("verification"):
                ver = msg["verification"]
                issues = ver.get("issues") or []
                ver_ok = (
                    ver["is_valid"]
                    if "is_valid" in ver
                    else (
                        ver.get("arithmetic_valid", True)
                        and ver.get("citations_valid", True)
                        and ver.get("formula_valid", True)
                        and ver.get("claims_supported", True)
                        and not issues
                    )
                )
                if msg.get("traces") or msg.get("computations") or not ver_ok:
                    if ver_ok and msg.get("status") == "partial":
                        st.caption("ℹ️ *Partial result: Grounded in tool observations; review citations/details.*")
                    elif ver_ok:
                        st.caption("✅ *Verification: Output verified against tool observations (0 issues).*")
                    else:
                        detail = "; ".join(str(x) for x in issues) if issues else ver.get("error_summary", "Check output limitations.")
                        st.caption(f"⚠️ *Verification warning: {detail}*")

with side_col:
    st.subheader("🔍 Context & Agent Traces")

    # Latest message metadata
    latest_msg = st.session_state.messages[-1] if st.session_state.messages else None

    if latest_msg and latest_msg.get("role") == "assistant":
        # Sources Panel
        st.markdown("#### 📚 Verified Source Passages")
        sources = latest_msg.get("sources", [])
        if sources:
            for idx, s in enumerate(sources):
                title = s.get("title", s.get("source_id", "Course Textbook"))
                chunk_id = s.get("chunk_id", f"chunk_{idx+1}")
                text = s.get("text", s.get("snippet", "No passage available."))
                with st.expander(f"[{title} | {chunk_id}]", expanded=(idx == 0)):
                    st.markdown(f"**Document Title:** {title}")
                    st.markdown(f"**Chunk ID:** `{chunk_id}`")
                    st.markdown(f"**Supporting Passage:**\n> {text}")
        else:
            st.info("No external retrieval passages were required or cited for this response.")

        st.markdown("---")

        # Collapsible Agent Traces
        st.markdown("#### 🛠️ Collapsible Agent Trace Summary")
        traces = latest_msg.get("traces", [])
        if traces:
            for i, tr in enumerate(traces, start=1):
                tool_name = tr.get("tool_name", "unknown")
                success_icon = "✅" if tr.get("success") else "❌"
                with st.expander(f"Step {i}: {success_icon} `{tool_name}` ({tr.get('duration_seconds', 0.0)}s)"):
                    st.markdown(f"**Action / Tool:** `{tool_name}`")
                    st.markdown("**Arguments:**")
                    st.json(tr.get("arguments", {}))
                    st.markdown("**Observation / Result:**")
                    st.json(tr.get("observation", {}))
        else:
            msg_status = latest_msg.get("status", "success")
            if msg_status == "refused":
                st.info("Refused by safety/policy filter (0 external tool steps).")
            elif msg_status == "partial":
                st.info("No external tool steps executed (partial/clarification response).")
            else:
                st.info("Direct answer or greeting (0 external tool steps).")

# ------------------------------------------------------------------------------
# Query Input Box (Handles user typed query or sidebar preset prefill)
# ------------------------------------------------------------------------------
default_prompt = st.session_state.prefill_query or ""
user_input = st.chat_input("Ask a machine learning question, derivation, or calculation problem...")

if default_prompt and not user_input:
    user_input = default_prompt
    st.session_state.prefill_query = None

if user_input:
    process_query(user_input)
    st.rerun()

# ------------------------------------------------------------------------------
# System Footer (Rule 5 & Requirement 1: Immutably visible versions)
# ------------------------------------------------------------------------------
st.markdown("---")
f_col1, f_col2, f_col3 = st.columns(3)
active_footer_mode = st.session_state.get("model_mode", MODEL_MODE_M2_AGENT)
if active_footer_mode == MODEL_MODE_M2_AGENT:
    active_footer_ckpt = AGENT_CHECKPOINT_NAME
elif active_footer_mode == MODEL_MODE_TRAINED:
    active_footer_ckpt = CHECKPOINT_NAME
else:
    active_footer_ckpt = "rule-based-stub (none)"

with f_col1:
    st.caption(f"**Student Model:** `{STUDENT_MODEL_NAME}`")
    st.caption(f"**Checkpoint:** `{active_footer_ckpt}`")
with f_col2:
    st.caption(f"**Corpus Version:** `{DATA_CORPUS_VERSION}`")
    st.caption(f"**Tokenizer:** `{TOKENIZER_VERSION}`")
with f_col3:
    st.caption(f"**RAG Index:** `{VECTOR_INDEX_VERSION}`")
    st.caption(f"**Agent Prompt:** `{DEFAULT_PROMPT_VERSION}` | **App:** `{APP_VERSION}`")

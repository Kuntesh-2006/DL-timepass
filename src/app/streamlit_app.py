"""Streamlit interactive application for undergraduate ML education tutoring."""

import streamlit as st
from src.agent.planner import ReActPlanner
from src.agent.router import ToolRouter
from src.retrieval.index import VectorIndex
from src.safety.policy import check_educational_policy
from src.safety.redaction import redact_pii
from src.safety.validation import detect_prompt_injection
from src.tools.calculator_tool import CalculatorTool
from src.tools.retrieval_tool import RetrievalTool

st.set_page_config(
    page_title="Domain ML Education Assistant",
    page_icon="🎓",
    layout="wide",
)

st.title("🎓 Undergraduate Machine Learning Education Assistant")
st.caption("Powered by a Scratch-Trained Compact LLM (35M Parameters) + Agentic Tool-Use Layer")

# Initialize tools and router in session state
if "router" not in st.session_state:
    index = VectorIndex(dim=384)
    # Add dummy curriculum entry for demo
    import numpy as np
    dummy_vec = np.random.randn(1, 384).astype(np.float32)
    index.add(dummy_vec, [{"text": "Gradient Descent is a first-order iterative optimization algorithm for finding a local minimum of a differentiable function.", "source_id": "PRML_CH05"}])

    router = ToolRouter(timeout_seconds=5.0)
    router.register_tool("calculator_tool", CalculatorTool())
    router.register_tool("retrieval_tool", RetrievalTool(index=index, top_k=2))

    st.session_state.router = router
    st.session_state.planner = ReActPlanner(router=router, max_steps=5)

with st.sidebar:
    st.header("⚙️ Architecture Details")
    st.info("**Student Model:** 35.4M Parameters (Pure PyTorch, Zero Pretrained LM Weights)")
    st.markdown("- **Layers:** 8 Decoder Blocks")
    st.markdown("- **Hidden Dim:** 512 | Heads: 8")
    st.markdown("- **Context:** 512 tokens")
    st.markdown("- **Vocab:** 16,384 BPE")
    st.markdown("---")
    st.subheader("🛡️ Safety Controls")
    st.success("AST Calculator (No eval/exec)")
    st.success("Strict Read-Only Access")
    st.success("Hard 5-Step Agent Limit")

query = st.text_input("Enter your Machine Learning question or derivation problem:", "What is Gradient Descent?")

if st.button("Submit Query", type="primary"):
    with st.spinner("Processing through safety filters and ReAct agent..."):
        # 1. PII Redaction
        clean_q = redact_pii(query)

        # 2. Injection & Policy check
        is_inj, inj_msg = detect_prompt_injection(clean_q)
        is_pol, pol_msg = check_educational_policy(clean_q)

        if is_inj:
            st.error(f"Security Alert: {inj_msg}")
        elif not is_pol:
            st.warning(f"Policy Alert: {pol_msg}")
        else:
            response = st.session_state.planner.run(clean_q)

            st.subheader("💡 Assistant Response")
            st.write(response.answer)

            col1, col2 = st.columns(2)
            with col1:
                st.metric("Reasoning Steps", response.steps_taken)
            with col2:
                st.metric("Tools Invoked", ", ".join(response.tools_used) or "None")

            if response.citations:
                st.subheader("📚 Verified References")
                for cite in response.citations:
                    st.markdown(f"- *{cite.get('text', '')}* (Source: `{cite.get('source_metadata', {}).get('source_id', 'textbook')}`)")

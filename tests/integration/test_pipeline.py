"""Integration tests for the end-to-end agentic RAG and tool loop."""

import numpy as np
from src.agent.planner import ReActPlanner
from src.agent.router import ToolRouter
from src.agent.verifier import OutputVerifier
from src.retrieval.index import VectorIndex
from src.tools.calculator_tool import CalculatorTool
from src.tools.retrieval_tool import RetrievalTool


def test_agent_react_pipeline_calculator():
    """Test full agent loop with AST calculator invocation."""
    router = ToolRouter(timeout_seconds=2.0)
    router.register_tool("calculator_tool", CalculatorTool())

    planner = ReActPlanner(router=router, max_steps=5)
    query = "Calculate 12 * 8 + 4 for the loss function value"
    response = planner.run(query)

    assert response.steps_taken <= 5
    assert "calculator_tool" in response.tools_used
    assert response.confidence > 0.0

    verifier = OutputVerifier()
    res = verifier.verify(response)
    assert res["valid"] is True


def test_agent_react_pipeline_retrieval():
    """Test full agent loop with vector retrieval invocation."""
    index = VectorIndex(dim=4)
    dummy_vecs = np.array([[0.5, 0.5, 0.5, 0.5]], dtype=np.float32)
    index.add(dummy_vecs, [{"text": "Support Vector Machine finds optimal separating hyperplane.", "source_id": "ML_TEXTBOOK_01"}])

    router = ToolRouter(timeout_seconds=2.0)
    router.register_tool("retrieval_tool", RetrievalTool(index=index))

    planner = ReActPlanner(router=router, max_steps=5)
    query = "What is a Support Vector Machine?"
    response = planner.run(query)

    assert response.steps_taken <= 5
    assert "retrieval_tool" in response.tools_used
    assert len(response.citations) > 0

"""Unit tests for allowlisted tools (Rule 8)."""

from src.retrieval.index import VectorIndex
from src.tools.calculator_tool import CalculatorTool
from src.tools.retrieval_tool import RetrievalTool
import numpy as np


def test_calculator_tool_valid():
    calc = CalculatorTool()
    res = calc.run("10 * (5 + 3) / 2")
    assert res["success"] is True
    assert res["result"] == 40.0

    res2 = calc.run("sqrt(16) + log(e)")
    assert res2["success"] is True
    assert abs(res2["result"] - 5.0) < 1e-4


def test_calculator_tool_security():
    """Verify calculator rejects unsafe constructs and code execution attempts (Rule 8)."""
    calc = CalculatorTool()
    # Reject python builtins / RCE attempts
    assert calc.run("__import__('os').system('ls')")["success"] is False
    assert calc.run("open('passwords.txt')")["success"] is False
    assert calc.run("exec('x = 1')")["success"] is False
    assert calc.run("2 ** 1000")["success"] is False  # Large exponent check


def test_retrieval_tool():
    index = VectorIndex(dim=4)
    dummy_vecs = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]], dtype=np.float32)
    metadata = [{"text": "Gradient Descent", "source_id": "S1"}, {"text": "Decision Trees", "source_id": "S2"}]
    index.add(dummy_vecs, metadata)

    tool = RetrievalTool(index=index, top_k=1)
    res = tool.run("Optimization")
    assert res["success"] is True
    assert len(res["results"]) == 1

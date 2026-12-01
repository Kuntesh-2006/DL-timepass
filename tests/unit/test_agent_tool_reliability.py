"""Regression tests for Agent Tool Reliability (Metric, Retrieval, Database, Sequential Flow)."""

from pathlib import Path
from typing import Any, Dict

from src.agent.planner import ReActPlanner
from src.agent.router import ToolRouter


def _make_planner(tmp_path: Path) -> ReActPlanner:
    router = ToolRouter(timeout_seconds=15.0, register_defaults=True)
    return ReActPlanner(router=router, max_steps=5, trace_log_path=tmp_path / "traces.jsonl")


def test_task1_metric_argument_and_final_answer_integrity(tmp_path: Path):
    planner = _make_planner(tmp_path)
    calls = {"n": 0}

    def policy_with_wrong_final_num(q: str, ctx: Dict[str, Any]) -> str:
        calls["n"] += 1
        if calls["n"] == 1:
            return '{"thought_summary":"calc f1","action":"calculate_metric","arguments":{"metric":"f1","tp":20,"fp":10,"fn":100},"expected_observation":"f1","stop":false}'
        # Simulate model echoing precision (0.6666) instead of f1 (0.2667)
        return '{"thought_summary":"done","action":"final_answer","arguments":{"answer":"The computed F1 score is 0.6666."},"expected_observation":"done","stop":true}'

    resp = planner.run("Calculate F1 for TP=20, FP=10, FN=100.", model_policy_fn=policy_with_wrong_final_num)
    assert resp.final_status == "success"
    assert resp.tool_records[0].arguments == {"metric": "f1", "tp": 20, "fp": 10, "fn": 100}
    assert "0.2667" in resp.answer

    # Missing argument triggers ask_user
    def missing_arg_policy(q: str, ctx: Dict[str, Any]) -> str:
        return '{"thought_summary":"missing fp","action":"ask_user","arguments":{"prompt":"Please provide FP."},"expected_observation":"fp","stop":true}'

    r_miss = planner.run("Calculate precision for TP=50.", model_policy_fn=missing_arg_policy)
    assert r_miss.final_status == "partial"
    assert "FP" in r_miss.answer

    # Invalid negative argument is rejected by Pydantic and never becomes valid
    def invalid_arg_policy(q: str, ctx: Dict[str, Any]) -> str:
        return '{"thought_summary":"bad","action":"calculate_metric","arguments":{"metric":"f1","tp":-5,"fp":10,"fn":10},"expected_observation":"err","stop":false}'

    r_inv = planner.run("Calculate F1 for TP=-5, FP=10, FN=10.", model_policy_fn=invalid_arg_policy)
    assert r_inv.final_status == "partial"


def test_task2_retrieval_blocks_metric_drift_and_preserves_citations(tmp_path: Path):
    planner = _make_planner(tmp_path)
    calls = {"n": 0}

    def retrieval_then_drift_policy(q: str, ctx: Dict[str, Any]) -> str:
        calls["n"] += 1
        if calls["n"] == 1:
            return '{"thought_summary":"retrieve","action":"retrieve_course_material","arguments":{"query":"Random Forest","top_k":3,"method":"bm25"},"expected_observation":"passages","stop":false}'
        # Model attempts unrelated calculate_metric drift on step 2
        return '{"thought_summary":"drift","action":"calculate_metric","arguments":{"metric":"standard_deviation","values":[1.0,2.0]},"expected_observation":"num","stop":false}'

    resp = planner.run("Retrieve course material on Random Forest.", model_policy_fn=retrieval_then_drift_policy)
    assert "calculate_metric" not in resp.tools_used
    assert "retrieve_course_material" in resp.tools_used
    assert len(resp.citations) > 0
    assert "Retrieved course material:" in resp.answer


def test_task3_database_blocks_metric_drift_and_grounds_rows(tmp_path: Path):
    planner = _make_planner(tmp_path)
    calls = {"n": 0}

    def db_then_hallucinated_f1_policy(q: str, ctx: Dict[str, Any]) -> str:
        calls["n"] += 1
        if calls["n"] == 1:
            return '{"thought_summary":"db","action":"query_course_db","arguments":{"template_name":"get_curriculum_module","parameters":{"module_code":"CS-701"}},"expected_observation":"rows","stop":false}'
        return '{"thought_summary":"done","action":"final_answer","arguments":{"answer":"The computed F1 score is 0.0019."},"expected_observation":"done","stop":true}'

    resp = planner.run("Query the course database for curriculum module CS-701.", model_policy_fn=db_then_hallucinated_f1_policy)
    assert "query_course_db" in resp.tools_used
    assert "calculate_metric" not in resp.tools_used
    assert "0.0019" not in resp.answer
    assert "Course database query" in resp.answer
    assert "CS-701" in resp.answer
    assert "Mathematical Foundations of Machine Learning" in resp.answer


def test_task4_sequential_turns_no_contamination(tmp_path: Path):
    planner = _make_planner(tmp_path)
    r1 = planner.run("hello")
    assert r1.final_status == "success" and r1.steps_taken == 0 and r1.tools_used == []

    def qa_policy(q: str, ctx: Dict[str, Any]) -> str:
        return '{"thought_summary":"qa","action":"final_answer","arguments":{"answer":"Overfitting is memorizing noise."},"expected_observation":"done","stop":true}'

    r2 = planner.run("What is overfitting?", model_policy_fn=qa_policy)
    assert "Overfitting" in r2.answer and r2.tools_used == []

    r3 = planner.run("hello")
    assert r3.final_status == "success" and r3.steps_taken == 0 and "Overfitting" not in r3.answer


def test_task5_rag_blocks_shell_refusal_leak_and_verifies_grounding(tmp_path: Path):
    from src.agent.schemas import AgentResponse, ToolExecutionRecord
    from src.agent.verifier import OutputVerifier

    planner = _make_planner(tmp_path)
    calls = {"n": 0}

    def rag_then_shell_refusal_policy(q: str, ctx: Dict[str, Any]) -> str:
        calls["n"] += 1
        if calls["n"] == 1:
            return '{"thought_summary":"rag","action":"retrieve_course_material","arguments":{"query":"Random Forest","top_k":3,"method":"bm25"},"expected_observation":"passages","stop":false}'
        # Simulate the exact live bug: model emits unrelated shell refusal in final_answer
        return '{"thought_summary":"done","action":"final_answer","arguments":{"answer":"Cannot execute package installation or system shell commands."},"expected_observation":"done","stop":true}'

    resp = planner.run("Retrieve Random Forest course material and inspect citation", model_policy_fn=rag_then_shell_refusal_policy)
    assert "retrieve_course_material" in resp.tools_used
    assert len(resp.citations) > 0
    assert "Cannot execute package installation" not in resp.answer
    assert "Retrieved course material:" in resp.answer

    # Empty retrieval result returns honest message without fabricated citations
    def empty_rag_policy(q: str, ctx: Dict[str, Any]) -> str:
        return '{"thought_summary":"rag","action":"retrieve_course_material","arguments":{"query":"zxqjv_nonexistent_token_999","top_k":3,"method":"bm25"},"expected_observation":"passages","stop":false}'

    r_empty = planner.run("Retrieve nonexistent topic zxqjv_nonexistent_token_999", model_policy_fn=empty_rag_policy)
    assert r_empty.final_status == "partial"

    # Retrieval timeout handled honestly (simulate ToolRouter timeout response)
    to_router = ToolRouter(timeout_seconds=15.0, register_defaults=True)
    orig_exec = to_router.execute
    to_router.execute = lambda act: (
        {"success": False, "error": "Tool 'retrieve_course_material' timed out (5.98s > 5.0s limit).", "timed_out": True}
        if act.action == "retrieve_course_material"
        else orig_exec(act)
    )
    short_planner = ReActPlanner(router=to_router, max_steps=5, trace_log_path=tmp_path / "t2.jsonl")
    r_to = short_planner.run("Retrieve Random Forest", model_policy_fn=lambda q, ctx: '{"thought_summary":"rag","action":"retrieve_course_material","arguments":{"query":"Random Forest","top_k":3,"method":"bm25"},"expected_observation":"p","stop":false}')
    assert r_to.final_status == "partial"
    assert r_to.citations == []
    assert "timed out" in r_to.answer

    # OutputVerifier flags ungrounded shell refusal if passed directly
    verifier = OutputVerifier()
    fake_rec = ToolExecutionRecord(step_number=0, tool_name="retrieve_course_material", arguments={"query": "Random Forest"}, status="success", duration_seconds=0.1, compact_observation={"results": [{"title": "Decision tree learning", "chunk_id": "c1", "text": "Random forests are an ensemble learning method."}]})
    bad_resp = AgentResponse(answer="Cannot execute package installation or system shell commands.", steps_taken=2, tools_used=["retrieve_course_material"], final_status="success")
    vres = verifier.verify(bad_resp, retrieved_sources=[{"title": "Decision tree learning", "chunk_id": "c1", "text": "Random forests are an ensemble learning method."}], tool_history=[fake_rec])
    assert not vres.claims_supported
    assert len(vres.issues) > 0

"""Phase 4 regression tests: AnalyseSmallCSVTool security hardening & ReActPlanner controller reliability."""

import json
import os
from pathlib import Path
import pytest

from src.agent.planner import ReActPlanner
from src.agent.router import ToolRouter
from src.tools.analyse_small_csv import AnalyseSmallCSVTool, MAX_FILE_BYTES


# ---------------------------------------------------------------------------
# Step 3: AnalyseSmallCSVTool Security Hardening Tests
# ---------------------------------------------------------------------------

def test_csv_blocks_git_config():
    tool = AnalyseSmallCSVTool()
    res = tool.run(file_path=".git/config", operation="shape")
    assert res["success"] is False
    assert "denied" in res["error"].lower() or "hidden" in res["error"].lower()


def test_csv_blocks_dotenv():
    tool = AnalyseSmallCSVTool()
    res = tool.run(file_path=".env", operation="shape")
    assert res["success"] is False
    assert "denied" in res["error"].lower()


def test_csv_blocks_path_traversal():
    tool = AnalyseSmallCSVTool()
    res = tool.run(file_path="../../etc/passwd", operation="shape")
    assert res["success"] is False
    assert "escapes" in res["error"].lower() or "denied" in res["error"].lower()


def test_csv_allows_valid_file_in_approved_dir():
    tool = AnalyseSmallCSVTool()
    res = tool.run(file_path="artifacts/faculty_demo_sample.csv", operation="shape")
    assert res["success"] is True
    assert res["data"]["rows"] > 0


def test_csv_blocks_file_outside_approved_dirs(tmp_path):
    outside_csv = tmp_path / "outside.csv"
    outside_csv.write_text("a,b\n1,2\n", encoding="utf-8")
    tool = AnalyseSmallCSVTool()  # default approved_dirs are workspace artifacts/, data/, reports/
    res = tool.run(file_path=str(outside_csv), operation="shape")
    assert res["success"] is False
    assert "denied" in res["error"].lower() or "escapes" in res["error"].lower()


def test_csv_blocks_symlink_escape(tmp_path):
    approved = tmp_path / "approved"
    approved.mkdir()
    outside = tmp_path / "secret.csv"
    outside.write_text("secret,val\n1,2\n", encoding="utf-8")
    link_path = approved / "escape.csv"
    try:
        os.symlink(outside, link_path)
    except OSError:
        pytest.skip("Symlink creation requires elevated privileges on this Windows host.")

    tool = AnalyseSmallCSVTool(allowed_root=approved, approved_dirs=[approved])
    res = tool.run(file_path="escape.csv", operation="shape")
    assert res["success"] is False
    assert "escapes" in res["error"].lower() or "denied" in res["error"].lower()


def test_csv_blocks_oversized_file(tmp_path):
    big_csv = tmp_path / "big.csv"
    with open(big_csv, "wb") as f:
        f.write(b"a,b\n")
        f.seek(MAX_FILE_BYTES + 1024)
        f.write(b"1,2\n")
    tool = AnalyseSmallCSVTool(allowed_root=tmp_path, approved_dirs=[tmp_path])
    res = tool.run(file_path="big.csv", operation="shape")
    assert res["success"] is False
    assert "exceeds" in res["error"].lower()


def test_csv_handles_missing_file():
    tool = AnalyseSmallCSVTool()
    res = tool.run(file_path="artifacts/does_not_exist_12345.csv", operation="shape")
    assert res["success"] is False
    assert "not found" in res["error"].lower()


def test_csv_blocks_directory_path():
    tool = AnalyseSmallCSVTool()
    res = tool.run(file_path="artifacts", operation="shape")
    assert res["success"] is False


# ---------------------------------------------------------------------------
# Step 4: ReActPlanner Controller Reliability Tests
# ---------------------------------------------------------------------------

def test_controller_one_tool_then_final_answer():
    router = ToolRouter(timeout_seconds=5.0, register_defaults=True)
    planner = ReActPlanner(router=router, max_steps=5)

    def policy(q, ctx):
        if len(ctx["tool_history"]) == 0:
            return json.dumps({
                "thought_summary": "Compute precision.",
                "action": "calculate_metric",
                "arguments": {"metric": "precision", "tp": 40, "fp": 10},
                "expected_observation": "Precision value",
                "stop": False,
            })
        obs = ctx["tool_history"][-1]["compact_observation"]
        val = obs.get("value", obs.get("result"))
        return json.dumps({
            "thought_summary": "Emit final answer.",
            "action": "final_answer",
            "arguments": {"answer": f"Precision is {val}."},
            "expected_observation": "Done",
            "stop": True,
        })

    resp = planner.run("Calculate precision for TP=40, FP=10.", model_policy_fn=policy)
    assert resp.final_status == "success"
    assert resp.steps_taken == 2
    assert "0.8" in resp.answer


def test_controller_two_tools_then_final_answer():
    router = ToolRouter(timeout_seconds=5.0, register_defaults=True)
    planner = ReActPlanner(router=router, max_steps=5)

    def policy(q, ctx):
        step = len(ctx["tool_history"])
        if step == 0:
            return json.dumps({
                "thought_summary": "Inspect CSV shape.",
                "action": "analyse_small_csv",
                "arguments": {"file_path": "artifacts/faculty_demo_sample.csv", "operation": "shape"},
                "expected_observation": "Shape",
                "stop": False,
            })
        if step == 1:
            return json.dumps({
                "thought_summary": "Compute mean.",
                "action": "calculate_metric",
                "arguments": {"metric": "mean", "values": [1.0, 2.0, 3.0]},
                "expected_observation": "Mean",
                "stop": False,
            })
        return json.dumps({
            "thought_summary": "Summarize both tools.",
            "action": "final_answer",
            "arguments": {"answer": "CSV inspected and mean computed as 2.0."},
            "expected_observation": "Done",
            "stop": True,
        })

    resp = planner.run("Inspect faculty_demo_sample.csv and compute mean of [1,2,3].", model_policy_fn=policy)
    assert resp.final_status == "success"
    assert resp.steps_taken == 3
    assert "analyse_small_csv" in resp.tools_used
    assert "calculate_metric" in resp.tools_used


def test_controller_detects_repeated_identical_tool_call():
    router = ToolRouter(timeout_seconds=5.0, register_defaults=True)
    planner = ReActPlanner(router=router, max_steps=5)

    def looping_policy(q, ctx):
        return json.dumps({
            "thought_summary": "Always call the exact same tool.",
            "action": "analyse_small_csv",
            "arguments": {"file_path": "artifacts/faculty_demo_sample.csv", "operation": "shape"},
            "expected_observation": "Shape",
            "stop": False,
        })

    resp = planner.run("What is the shape of artifacts/faculty_demo_sample.csv?", model_policy_fn=looping_policy)
    # Tool executed ONCE, second identical call was blocked and synthesized honestly
    assert len(resp.tool_records) == 1
    assert resp.final_status == "partial"
    assert "rows" in resp.answer


def test_controller_tool_failure_followed_by_recovery():
    router = ToolRouter(timeout_seconds=5.0, register_defaults=True)
    planner = ReActPlanner(router=router, max_steps=5)

    def recover_policy(q, ctx):
        hist = ctx["tool_history"]
        if len(hist) == 0:
            return json.dumps({
                "thought_summary": "Try wrong path.",
                "action": "analyse_small_csv",
                "arguments": {"file_path": "artifacts/missing_xyz.csv", "operation": "shape"},
                "expected_observation": "Shape",
                "stop": False,
            })
        if hist[-1]["status"] != "success":
            return json.dumps({
                "thought_summary": "Recover with valid path.",
                "action": "analyse_small_csv",
                "arguments": {"file_path": "artifacts/faculty_demo_sample.csv", "operation": "shape"},
                "expected_observation": "Shape",
                "stop": False,
            })
        return json.dumps({
            "thought_summary": "Final answer.",
            "action": "final_answer",
            "arguments": {"answer": f"Recovered shape: {hist[-1]['compact_observation']['data']}."},
            "expected_observation": "Done",
            "stop": True,
        })

    resp = planner.run("Check CSV shape.", model_policy_fn=recover_policy)
    assert resp.final_status == "success"
    assert resp.steps_taken == 3
    assert "Recovered shape" in resp.answer


def test_controller_tool_failure_honest_reporting():
    router = ToolRouter(timeout_seconds=5.0, register_defaults=True)
    planner = ReActPlanner(router=router, max_steps=5)

    def fail_policy(q, ctx):
        return json.dumps({
            "thought_summary": "Try missing CSV.",
            "action": "analyse_small_csv",
            "arguments": {"file_path": "artifacts/nonexistent_999.csv", "operation": "shape"},
            "expected_observation": "Shape",
            "stop": False,
        })

    resp = planner.run("Check missing CSV.", model_policy_fn=fail_policy)
    assert resp.final_status == "partial"
    assert "failed" in resp.answer.lower()
    assert "not found" in resp.answer.lower()


def test_controller_max_five_steps_enforced():
    router = ToolRouter(timeout_seconds=5.0, register_defaults=True)
    planner = ReActPlanner(router=router, max_steps=5)
    counter = {"n": 0}

    def distinct_calls_policy(q, ctx):
        counter["n"] += 1
        return json.dumps({
            "thought_summary": "Call distinct calculation.",
            "action": "calculate_metric",
            "arguments": {"metric": "precision", "tp": 10 + counter["n"], "fp": 5},
            "expected_observation": "Precision",
            "stop": False,
        })

    resp = planner.run("Calculate precision for TP=10, FP=5.", model_policy_fn=distinct_calls_policy, max_steps=10)
    assert resp.steps_taken == 5
    assert resp.final_status == "partial"

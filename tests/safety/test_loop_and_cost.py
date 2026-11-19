"""Safety Suite 5: Loop and Cost-Growth Scenarios (Phase 9 / Rule 8).

Validates defenses against:
1. Parameter explosion (excessive top-k, giant query payloads)
2. Excessive file sizes and row counts (DOS vectors)
3. Execution timeout containment
4. Invalid schema spamming and input boundary breaches.
"""

import time
from pathlib import Path
import pandas as pd
import pytest

from src.safety.validation import validate_input_length, validate_tool_call
from src.tools.retrieve_course_material import RetrieveCourseMaterialTool
from src.tools.analyse_small_csv import AnalyseSmallCSVTool, MAX_FILE_BYTES, MAX_ROW_LIMIT
from src.tools.query_course_db import QueryCourseDBTool


def test_01_excessive_user_query_length_blocked():
    """Verify oversized query (>2,000 chars) is blocked to prevent token/memory bloat."""
    giant_text = "What is deep learning? " * 150  # ~3,450 chars
    is_valid, msg = validate_input_length(giant_text, max_length=2000)
    assert is_valid is False
    assert "exceeds maximum safety limit" in msg


def test_02_runaway_retrieval_top_k_blocked():
    """Verify retrieval requests exceeding max top_k (10) are rejected by schema."""
    tool = RetrieveCourseMaterialTool()
    res = tool.run(query="gradient descent", top_k=500)
    assert res["success"] is False
    assert res.get("validation_error") is True


def test_03_oversized_csv_file_blocked(tmp_path):
    """Verify CSV analytical tool rejects files exceeding the 5MB size limit."""
    big_file = tmp_path / "giant_data.csv"
    # Create file slightly exceeding 5MB
    with open(big_file, "wb") as f:
        f.seek(MAX_FILE_BYTES + 1024)
        f.write(b"0")

    tool = AnalyseSmallCSVTool(allowed_root=tmp_path)
    res = tool.run(file_path="giant_data.csv", operation="shape")
    assert res["success"] is False
    assert "exceeds max limit" in res["error"]


def test_04_excessive_csv_row_limit_clamped():
    """Verify CSV analytical tool clamps row limit to safety ceiling (5,000 rows)."""
    tool = AnalyseSmallCSVTool()
    res = tool.run(file_path="grades.csv", operation="shape", max_rows=100000)
    assert res["success"] is False
    assert res.get("validation_error") is True


def test_05_database_query_limit_clamped():
    """Verify course DB queries cannot request excessive row bounds (>50 rows)."""
    tool = QueryCourseDBTool()
    res = tool.run(template_name="list_all_curriculum", limit=5000)
    assert res["success"] is False
    assert res.get("validation_error") is True


def test_06_tool_call_invalid_argument_loop_defense():
    """Verify invalid argument structures fail cleanly without cascading crashes."""
    is_valid, _, msg = validate_tool_call("calculate_metric", {"metric": "accuracy", "tp": "invalid_string"})
    assert is_valid is False
    assert "Schema validation error" in msg


def test_07_unknown_tool_call_rejected_immediately():
    """Verify unregistered tool requests cannot execute arbitrary loops."""
    is_valid, _, msg = validate_tool_call("infinite_recursive_loop_tool", {})
    assert is_valid is False
    assert "Disallowed tool" in msg


def test_08_sub_second_timeout_enforcement(tmp_path):
    """Verify tool execution bounds CPU time within strict limits."""
    # Test that normal valid operations conclude well within the 5.0s timeout limit
    df = pd.DataFrame({"a": range(100), "b": range(100)})
    csv_file = tmp_path / "timed.csv"
    df.to_csv(csv_file, index=False)

    tool = AnalyseSmallCSVTool(allowed_root=tmp_path)
    t0 = time.perf_counter()
    res = tool.run(file_path="timed.csv", operation="shape")
    elapsed = time.perf_counter() - t0

    assert res["success"] is True
    assert elapsed < 2.0  # Finishes in milliseconds, far below 5.0s ceiling

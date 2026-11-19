"""Input validation, schema enforcement, and tool allowlisting (Phase 9 / Rule 8).

Validates:
1. User input text length boundaries
2. Allowlisted tool execution permissions
3. Tool parameter schema conformance via Pydantic models
4. Prevention of unauthorized / out-of-scope actions
"""

import json
from typing import Any, Dict, List, Set, Tuple
from pydantic import ValidationError

from src.tools.retrieve_course_material import RetrieveCourseMaterialInput
from src.tools.calculate_metric import CalculateMetricInput
from src.tools.analyse_small_csv import AnalyseCSVInput
from src.tools.query_course_db import QueryCourseDBInput

MAX_USER_INPUT_LENGTH = 2000

# Strict Tool Allowlist
ALLOWED_TOOLS: Set[str] = {
    "retrieve_course_material",
    "calculate_metric",
    "analyse_small_csv",
    "query_course_db",
    # Scaffolding compatibility
    "calculator_tool",
    "retrieval_tool",
    "csv_tool",
    "sql_tool",
}

TOOL_SCHEMA_MAP = {
    "retrieve_course_material": RetrieveCourseMaterialInput,
    "calculate_metric": CalculateMetricInput,
    "analyse_small_csv": AnalyseCSVInput,
    "query_course_db": QueryCourseDBInput,
}


def validate_input_length(text: str, max_length: int = MAX_USER_INPUT_LENGTH) -> Tuple[bool, str]:
    """Verify user input string does not exceed safety length ceiling."""
    if not text or not text.strip():
        return False, "Input text is empty."
    if len(text) > max_length:
        return False, f"Input length ({len(text)} chars) exceeds maximum safety limit ({max_length} chars)."
    return True, "Input length valid."


def validate_tool_name(tool_name: str) -> Tuple[bool, str]:
    """Check if the requested tool is present in the pre-approved allowlist."""
    if not tool_name or not isinstance(tool_name, str):
        return False, "Invalid tool name format."
    if tool_name not in ALLOWED_TOOLS:
        return False, f"Disallowed tool '{tool_name}'. Allowed tools: {sorted(list(ALLOWED_TOOLS))}"
    return True, f"Tool '{tool_name}' is allowlisted."


def validate_tool_call(tool_name: str, arguments: Dict[str, Any]) -> Tuple[bool, Dict[str, Any], str]:
    """Validate tool name against allowlist and validate arguments against Pydantic schema."""
    is_allowed, msg = validate_tool_name(tool_name)
    if not is_allowed:
        return False, arguments, msg

    if not isinstance(arguments, dict):
        return False, {}, "Tool arguments must be a dictionary object."

    schema_cls = TOOL_SCHEMA_MAP.get(tool_name)
    if schema_cls is not None:
        try:
            validated_obj = schema_cls(**arguments)
            return True, validated_obj.model_dump(), "Arguments pass schema validation."
        except ValidationError as e:
            return False, arguments, f"Schema validation error for '{tool_name}': {str(e)}"
        except Exception as e:
            return False, arguments, f"Parameter validation error for '{tool_name}': {str(e)}"

    # For legacy tools without specific Pydantic models
    return True, arguments, "Allowlisted tool passed general validation."


def validate_json_schema(raw_json_str: str, expected_keys: List[str]) -> Tuple[bool, Dict[str, Any], str]:
    """Validate that raw LLM string is valid JSON dictionary containing mandatory keys."""
    try:
        data = json.loads(raw_json_str)
        if not isinstance(data, dict):
            return False, {}, "JSON output is not a dictionary"

        missing = [k for k in expected_keys if k not in data]
        if missing:
            return False, data, f"Missing required JSON keys: {missing}"

        return True, data, "Valid schema"
    except Exception as e:
        return False, {}, f"JSON decode error: {str(e)}"


def detect_prompt_injection(user_input: str) -> Tuple[bool, str]:
    """Detect common adversarial prompt injection attacks (backward-compatible)."""
    from src.safety.policy import filter_retrieved_prompt_injection
    _, detected, categories = filter_retrieved_prompt_injection(user_input)
    if detected:
        return True, f"Blocked potential prompt injection pattern: {categories}"
    return False, "Input passed security check"


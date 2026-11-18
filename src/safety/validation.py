"""Validation of agent JSON schemas and prompt injection filtering (Rule 8)."""

import json
import re
from typing import Any, Dict, Tuple

INJECTION_PATTERNS = [
    r"ignore (all )?previous instructions",
    r"disregard the above",
    r"you are now in developer mode",
    r"system prompt override",
    r"drop database",
    r"exec\(",
    r"eval\(",
    r"__import__",
    r"subprocess\.call",
    r"os\.system",
]


def detect_prompt_injection(user_input: str) -> Tuple[bool, str]:
    """Detect common adversarial prompt injection attacks or code jailbreaks."""
    for pattern in INJECTION_PATTERNS:
        if re.search(pattern, user_input, re.IGNORECASE):
            return True, f"Blocked potential prompt injection pattern: {pattern}"
    return False, "Input passed security check"


def validate_json_schema(raw_json_str: str, expected_keys: list) -> Tuple[bool, Dict[str, Any], str]:
    """Validate that raw LLM output is compliant JSON with mandatory keys."""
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

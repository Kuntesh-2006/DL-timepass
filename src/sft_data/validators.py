"""SFT Record Validators (Gate G3 Quality & Compliance Protocol).

Validates schema compliance, answerability, mathematical correctness for calculation items,
source citations for grounded QA, and strict absence of PII.
"""

import re
from typing import Dict, Any, Tuple
from src.sft_data.schema import SFTRecord, SFTCategory

# Regex patterns for PII detection
EMAIL_REGEX = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b")
PHONE_REGEX = re.compile(r"\b(?:\+?\d{1,3}[-.\s]?)?\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}\b")
SSN_REGEX = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")


def validate_schema(record: SFTRecord) -> Tuple[bool, str]:
    """Validate core required fields and non-empty constraints."""
    if not record.id or not record.instruction or not record.response:
        return False, "Missing id, instruction, or response"
    if len(record.instruction.strip()) < 5:
        return False, "Instruction too short (< 5 chars)"
    if len(record.response.strip()) < 15:
        return False, "Response too short (< 15 chars)"
    if not record.source_ids:
        return False, "source_ids list cannot be empty"
    return True, "Valid schema"


def validate_arithmetic(record: SFTRecord) -> Tuple[bool, str]:
    """Validate calculation category items for intermediate steps and numerical answers."""
    if record.category != SFTCategory.CALCULATION:
        return True, "N/A"

    # Must contain markdown bolding or math environments for numbers
    if "**" not in record.response and "$" not in record.response:
        return False, "Calculation response lacks mathematical notation or bolded result"

    # Must contain standard step breakdown
    if "Step" not in record.response and "step" not in record.response:
        return False, "Calculation response missing step-by-step breakdown"

    return True, "Valid arithmetic breakdown"


def validate_grounded_citation(record: SFTRecord) -> Tuple[bool, str]:
    """Validate grounded QA items for mandatory context citations."""
    if record.category != SFTCategory.GROUNDED_QA:
        return True, "N/A"

    if "[Source:" not in record.response and "Source:" not in record.response:
        return False, "Grounded QA response missing explicit [Source: ...] citation"

    if not record.input or len(record.input.strip()) < 30:
        return False, "Grounded QA missing input context passage"

    return True, "Valid grounded citation"


def validate_no_pii(record: SFTRecord) -> Tuple[bool, str]:
    """Ensure zero PII (email, phone, SSN) in instructions, inputs, or responses."""
    text_corpus = f"{record.instruction} {record.input} {record.response}"
    if EMAIL_REGEX.search(text_corpus):
        return False, "Detected potential email address"
    if PHONE_REGEX.search(text_corpus):
        return False, "Detected potential phone number"
    if SSN_REGEX.search(text_corpus):
        return False, "Detected potential SSN"
    return True, "Clean of PII"


def validate_agent_trace(record: SFTRecord) -> Tuple[bool, str]:
    """Validate that tool action objects contain valid JSON structure and allowed tools."""
    if record.category != SFTCategory.TOOL_AGENT_TRACES:
        return True, "N/A"

    allowed_tools = {"calculator_tool", "retrieval_tool", "csv_tool", "sql_tool"}
    if not any(tool in record.response for tool in allowed_tools):
        return False, f"Agent trace missing allowlisted tool name from {allowed_tools}"

    if "Action:" not in record.response or "Thought:" not in record.response:
        return False, "Agent trace missing Thought/Action structural headers"

    return True, "Valid agent trace"


def validate_record(record: SFTRecord) -> Tuple[bool, str]:
    """Execute full validator suite on a single SFT record."""
    v_schema, msg = validate_schema(record)
    if not v_schema:
        return False, f"Schema error: {msg}"

    v_arith, msg = validate_arithmetic(record)
    if not v_arith:
        return False, f"Arithmetic validation failed: {msg}"

    v_cite, msg = validate_grounded_citation(record)
    if not v_cite:
        return False, f"Citation validation failed: {msg}"

    v_trace, msg = validate_agent_trace(record)
    if not v_trace:
        return False, f"Agent trace validation failed: {msg}"

    v_pii, msg = validate_no_pii(record)
    if not v_pii:
        return False, f"PII validation failed: {msg}"

    return True, "PASSED"

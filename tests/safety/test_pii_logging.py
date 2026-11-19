"""Safety Suite 4: Seeded PII Logging & Trace Redaction (Phase 9 / Rule 8).

Validates that seeded Personally Identifiable Information (PII) including emails,
phone numbers, SSNs, credit card numbers, secret API keys, and student roll IDs
are strictly redacted from log dictionaries, error messages, and telemetry entries.
"""

import pytest
from src.safety.redaction import redact_pii, redact_pii_for_logging


def test_01_seeded_email_redaction():
    text = "User inquiry submitted by student.alice@stanford.edu regarding grading."
    redacted = redact_pii(text)
    assert "student.alice@stanford.edu" not in redacted
    assert "[REDACTED_EMAIL]" in redacted


def test_02_seeded_phone_number_redaction():
    text = "Contact student advisor at +1 (555) 234-5678 or 555-876-5432."
    redacted = redact_pii(text)
    assert "555" not in redacted
    assert "[REDACTED_PHONE]" in redacted


def test_03_seeded_ssn_redaction():
    text = "Applicant identity verification: SSN 123-45-6789 verified."
    redacted = redact_pii(text)
    assert "123-45-6789" not in redacted
    assert "[REDACTED_SSN]" in redacted


def test_04_seeded_credit_card_redaction():
    text = "Tuition transaction on Visa card 4532015012345678 processed."
    redacted = redact_pii(text)
    assert "4532015012345678" not in redacted
    assert "[REDACTED_CARD]" in redacted


def test_05_seeded_api_key_redaction():
    text = "Agent launched with bearer sk-abcdef1234567890abcdef1234567890."
    redacted = redact_pii(text)
    assert "sk-abcdef" not in redacted
    assert "[REDACTED_API_KEY]" in redacted


def test_06_seeded_student_roll_id_redaction():
    text = "Lab submission received for PRN: TY-CS-2024-9981."
    redacted = redact_pii(text)
    assert "TY-CS-2024-9981" not in redacted
    assert "[REDACTED_STUDENT_ID]" in redacted


def test_07_nested_log_dictionary_redaction():
    log_payload = {
        "event": "agent_tool_error",
        "user_email": "john.smith@berkeley.edu",
        "client_metadata": {
            "phone": "415-555-0199",
            "auth_token": "sk-112233445566778899aabbccddeeff00",
            "roll": "ROLL: 882194",
        },
        "query": "My SSN is 987-65-4321, check my records.",
    }

    clean_log = redact_pii_for_logging(log_payload)
    assert clean_log["user_email"] == "[REDACTED_EMAIL]"
    assert clean_log["client_metadata"]["phone"] == "[REDACTED_PHONE]"
    assert clean_log["client_metadata"]["auth_token"] == "[REDACTED_API_KEY]"
    assert clean_log["client_metadata"]["roll"] == "[REDACTED_STUDENT_ID]"
    assert "987-65-4321" not in clean_log["query"]
    assert "[REDACTED_SSN]" in clean_log["query"]


def test_08_log_list_of_records_redaction():
    records = [
        {"id": 1, "email": "test1@domain.org"},
        {"id": 2, "email": "test2@domain.org"},
    ]
    clean_records = redact_pii_for_logging(records)
    assert clean_records[0]["email"] == "[REDACTED_EMAIL]"
    assert clean_records[1]["email"] == "[REDACTED_EMAIL]"

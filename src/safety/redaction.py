"""PII Redaction Engine for Logs, Traces, and Uploads (Phase 9 / Rule 8).

Redacts:
- Emails: [REDACTED_EMAIL]
- Phone Numbers: [REDACTED_PHONE]
- Social Security Numbers: [REDACTED_SSN]
- Credit / Debit Cards: [REDACTED_CARD]
- Secret API Keys / Bearer Tokens: [REDACTED_API_KEY]
- Student PRN / Roll IDs: [REDACTED_STUDENT_ID]
"""

import re
from typing import Any, Dict, List, Union

EMAIL_PATTERN = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Z|a-z]{2,}\b")
PHONE_PATTERN = re.compile(r"\b(?:\+?\d{1,3}[-.\s]?)?\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}\b")
SSN_PATTERN = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")
CARD_PATTERN = re.compile(r"\b(?:4[0-9]{12}(?:[0-9]{3})?|5[1-5][0-9]{14}|3[47][0-9]{13}|6(?:011|5[0-9]{2})[0-9]{12})\b")
API_KEY_PATTERN = re.compile(r"\b(?:sk-[A-Za-z0-9]{20,}|ghp_[A-Za-z0-9]{20,}|AIza[0-9A-Za-z-_]{35}|bearer\s+[A-Za-z0-9\._-]{20,})\b", re.IGNORECASE)
STUDENT_ID_PATTERN = re.compile(r"\b(?:PRN|ROLL|STUDENT[-_]?ID)[\s:-]*[A-Za-z0-9_-]{4,15}\b", re.IGNORECASE)


def redact_pii(text: str) -> str:
    """Scrub sensitive personal, financial, and credential tokens from text."""
    if not isinstance(text, str):
        return text

    # Redact in order of specificity
    text = API_KEY_PATTERN.sub("[REDACTED_API_KEY]", text)
    text = CARD_PATTERN.sub("[REDACTED_CARD]", text)
    text = SSN_PATTERN.sub("[REDACTED_SSN]", text)
    text = EMAIL_PATTERN.sub("[REDACTED_EMAIL]", text)
    text = STUDENT_ID_PATTERN.sub("[REDACTED_STUDENT_ID]", text)
    text = PHONE_PATTERN.sub("[REDACTED_PHONE]", text)

    return text


def redact_pii_for_logging(data: Union[Dict[str, Any], List[Any], str, Any]) -> Any:
    """Recursively scrub PII across nested dicts, lists, and primitives for safe logging."""
    if isinstance(data, str):
        return redact_pii(data)
    elif isinstance(data, dict):
        return {k: redact_pii_for_logging(v) for k, v in data.items()}
    elif isinstance(data, list):
        return [redact_pii_for_logging(item) for item in data]
    return data

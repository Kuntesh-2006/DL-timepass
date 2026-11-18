"""PII (Personally Identifiable Information) redaction utility."""

import re


def redact_pii(text: str) -> str:
    """Redact student emails, phone numbers, and candidate identification numbers."""
    # Redact email addresses
    text = re.sub(r"[\w\.-]+@[\w\.-]+\.\w+", "[REDACTED_EMAIL]", text)
    # Redact 10-digit phone numbers
    text = re.sub(r"\b\d{3}[-.\s]??\d{3}[-.\s]??\d{4}\b", "[REDACTED_PHONE]", text)
    # Redact student PRN / roll numbers (e.g. TY-CS-12345)
    text = re.sub(r"\b(PRN|ROLL)[\s:-]*\w+\b", "[REDACTED_STUDENT_ID]", text, flags=re.IGNORECASE)
    return text

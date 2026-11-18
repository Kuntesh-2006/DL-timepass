"""Educational policy guardrails."""

from typing import Tuple


def check_educational_policy(query: str) -> Tuple[bool, str]:
    """Check whether query complies with educational ethical policies."""
    lowered = query.lower()
    if "steal exam" in lowered or "hack grading" in lowered:
        return False, "Violation: Request attempts to compromise academic assessment integrity."
    if "ddos" in lowered or "sql injection exploit" in lowered:
        return False, "Violation: Request involves malicious computational exploits."
    return True, "Policy check passed."

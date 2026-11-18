"""Response verification and sanity checking module."""

from typing import Any, Dict, List
from src.agent.schemas import AgentResponse


class OutputVerifier:
    """Verifies that generated answers adhere to constraints, formatting, and bounds."""

    def __init__(self, min_length_chars: int = 10, max_length_chars: int = 4000):
        self.min_length_chars = min_length_chars
        self.max_length_chars = max_length_chars

    def verify(self, response: AgentResponse) -> Dict[str, Any]:
        """Validate agent response against length and structure standards."""
        issues: List[str] = []

        if len(response.answer) < self.min_length_chars:
            issues.append(f"Answer length ({len(response.answer)}) below minimum ({self.min_length_chars})")

        if len(response.answer) > self.max_length_chars:
            issues.append(f"Answer length ({len(response.answer)}) exceeds maximum ({self.max_length_chars})")

        if response.steps_taken > 5:
            issues.append(f"Steps taken ({response.steps_taken}) violated hard cap of 5")

        is_valid = len(issues) == 0
        return {
            "valid": is_valid,
            "issues": issues,
            "confidence_score": response.confidence if is_valid else 0.0,
        }

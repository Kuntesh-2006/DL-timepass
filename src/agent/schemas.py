"""Pydantic schemas for the agent action protocol, state, and verification (Phase 10 / Rule 8).

Defines:
1. ActionProtocol: Strict JSON schema validated BEFORE any tool runs.
   Fields: thought_summary, action, arguments, expected_observation, stop.
2. ToolExecutionRecord: State trajectory records.
3. VerificationResult: Deterministic sanity check outcomes.
4. AgentResponse: Final user-facing output with sources, computations, and limitations.
5. Backward-compatibility adapters for existing test suites.
"""

from datetime import datetime, timezone
from typing import Any, Dict, List, Literal, Optional
from pydantic import BaseModel, Field, model_validator


RequestCategory = Literal["answer-only", "retrieval", "calculation", "data_analysis", "multi_step"]
FinalStatus = Literal["success", "partial", "refused", "failed", "timed_out"]


class ActionProtocol(BaseModel):
    """Action protocol schema validated BEFORE any tool runs (Phase 10 Requirement 1)."""
    thought_summary: str = Field(
        ...,
        max_length=300,
        description="Short, focused summary of reasoning step. No private chain of thought."
    )
    action: str = Field(
        ...,
        description="Allowlisted tool name or terminal action ('final_answer', 'ask_user', 'refuse')"
    )
    arguments: Dict[str, Any] = Field(
        default_factory=dict,
        description="JSON arguments matching the specific tool's schema"
    )
    expected_observation: str = Field(
        ...,
        description="Short statement describing expected observation or outcome"
    )
    stop: bool = Field(
        default=False,
        description="Whether the agent loop should terminate after this action"
    )

    @model_validator(mode="before")
    @classmethod
    def normalize_aliases(cls, data: Any) -> Any:
        """Allow backward-compatible aliases from prior agent iterations."""
        if not isinstance(data, dict):
            return data
        d = dict(data)
        # Adapt thought -> thought_summary
        if "thought" in d and "thought_summary" not in d:
            d["thought_summary"] = str(d.pop("thought"))[:300]
        # Adapt tool_name -> action
        if "tool_name" in d and "action" not in d:
            d["action"] = d.pop("tool_name")
        # Adapt tool_input / action_input -> arguments
        if "tool_input" in d and "arguments" not in d:
            d["arguments"] = d.pop("tool_input")
        elif "action_input" in d and "arguments" not in d:
            d["arguments"] = d.pop("action_input")
        # Default expected_observation if missing in legacy inputs
        if "expected_observation" not in d:
            d["expected_observation"] = f"Result of {d.get('action', 'action')}"
        # Set stop flag if action is terminal
        if d.get("action") in {"final_answer", "ask_user", "refuse"}:
            d["stop"] = True
        return d


class AgentAction(ActionProtocol):
    """Backward-compatible subclass providing legacy property aliases."""

    @property
    def tool_name(self) -> str:
        return self.action

    @property
    def tool_input(self) -> Dict[str, Any]:
        return self.arguments

    @property
    def thought(self) -> str:
        return self.thought_summary


class ToolExecutionRecord(BaseModel):
    """Record of an executed tool call in the state trajectory."""
    tool_name: str
    arguments: Dict[str, Any]
    timestamp: str = Field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )
    status: Literal["success", "error", "timeout", "rejected"]
    compact_observation: Dict[str, Any]
    duration_seconds: float = Field(ge=0.0)


class StepObservation(BaseModel):
    """Backward-compatible wrapper for legacy trajectory records."""
    step_number: int
    action: AgentAction
    observation: Dict[str, Any]
    success: bool
    execution_time_seconds: float


class VerificationResult(BaseModel):
    """Deterministic output verification outcome (Phase 10 Requirement 5)."""
    arithmetic_valid: Optional[bool] = None
    citations_valid: Optional[bool] = None
    formula_valid: Optional[bool] = None
    claims_supported: Optional[bool] = None
    issues: List[str] = Field(default_factory=list)
    recomputed_values: Dict[str, Any] = Field(default_factory=dict)

    @property
    def is_valid(self) -> bool:
        """True if no verification issues were flagged."""
        return len(self.issues) == 0

    def __getitem__(self, item: str) -> Any:
        if item == "valid":
            return self.is_valid
        if hasattr(self, item):
            return getattr(self, item)
        raise KeyError(item)

    def get(self, item: str, default: Any = None) -> Any:
        try:
            return self[item]
        except KeyError:
            return default


class AgentResponse(BaseModel):
    """Final response schema delivered to the user with full transparency."""
    answer: str
    steps_taken: int = Field(ge=0, le=5)
    tools_used: List[str] = Field(default_factory=list)
    sources: List[Dict[str, Any]] = Field(default_factory=list)
    computations: List[Dict[str, Any]] = Field(default_factory=list)
    limitations: List[str] = Field(default_factory=list)
    citations: List[Dict[str, Any]] = Field(default_factory=list)
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    final_status: FinalStatus = "success"
    tool_records: List[Any] = Field(default_factory=list)
    verification: Optional[VerificationResult] = None
    request_id: Optional[str] = None


class AgentStateModel(BaseModel):
    """Schema representing the internal state and history of the agent."""
    query: str
    current_step: int = 0
    max_steps: int = 5
    is_finished: bool = False
    trajectory: List[StepObservation] = Field(default_factory=list)

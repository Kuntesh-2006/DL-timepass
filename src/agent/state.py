"""Agent execution state and session memory tracker (Phase 10 / Rule 8).

Maintains:
1. AgentState: Request-level state with plan (max 5 steps), execution records,
   retrieved sources, deterministic verification result, and final status.
2. SessionMemory: Multi-turn session context for follow-up questions.
   PII-redacted by default and toggleable for ablation experiments.
"""

import uuid
from typing import Any, Dict, List, Optional
from src.agent.schemas import (
    ActionProtocol,
    AgentAction,
    FinalStatus,
    StepObservation,
    ToolExecutionRecord,
    VerificationResult,
)
from src.safety.redaction import redact_pii


class SessionMemory:
    """Manages multi-turn conversation memory with PII protection and ablation toggle."""

    def __init__(self, enable_memory: bool = True, session_id: Optional[str] = None):
        self.enable_memory = enable_memory
        self.session_id = session_id or str(uuid.uuid4())
        self.turns: List[Dict[str, Any]] = []

    def add_turn(
        self,
        user_goal: str,
        final_answer: str,
        tools_used: List[str],
        computations: Optional[List[Dict[str, Any]]] = None,
    ) -> None:
        """Store a completed interaction turn with PII scrubbing."""
        if not self.enable_memory:
            return

        # Redact any PII before retaining in session memory
        clean_goal = redact_pii(user_goal)
        clean_answer = redact_pii(final_answer)

        self.turns.append({
            "user_goal": clean_goal,
            "final_answer": clean_answer,
            "tools_used": list(tools_used),
            "computations": computations or [],
        })

    def get_context(self, max_turns: int = 3) -> str:
        """Retrieve recent interaction history formatted for context injection."""
        if not self.enable_memory or not self.turns:
            return ""

        recent = self.turns[-max_turns:]
        formatted_turns = []
        for idx, turn in enumerate(recent, 1):
            formatted_turns.append(
                f"[Turn {idx}]\nUser: {turn['user_goal']}\nAssistant: {turn['final_answer']}"
            )
        return "\n\n".join(formatted_turns)

    def clear(self) -> None:
        """Clear all session memory."""
        self.turns.clear()


class AgentState:
    """Tracks reasoning steps, tool history, citations, and enforces the hard 5-step cap."""

    def __init__(
        self,
        user_goal: str,
        max_steps: int = 5,
        request_id: Optional[str] = None,
        session_id: Optional[str] = None,
    ):
        self.request_id = request_id or str(uuid.uuid4())
        self.user_goal = user_goal
        self.max_steps = min(max_steps, 5)  # Strict hard cap of 5 steps
        self.step_number = 0
        self.plan: List[str] = []
        self.tool_history: List[ToolExecutionRecord] = []
        self.retrieved_sources: List[Dict[str, Any]] = []
        self.verification: Optional[VerificationResult] = None
        self.final_status: FinalStatus = "failed"
        self.is_finished: bool = False
        self.session_id = session_id

        # Backward compatibility aliases
        self.query = user_goal
        self.current_step = 0
        self.trajectory: List[StepObservation] = []

    def can_continue(self) -> bool:
        """Check if agent can continue without exceeding the 5-step maximum."""
        return (not self.is_finished) and (self.step_number < self.max_steps)

    def set_plan(self, plan: List[str]) -> None:
        """Set plan of at most 5 steps."""
        self.plan = list(plan)[:5]

    def record_tool_call(
        self,
        tool_name: str,
        arguments: Dict[str, Any],
        status: FinalStatus,
        compact_observation: Dict[str, Any],
        duration_seconds: float,
    ) -> None:
        """Record an executed tool call in tool history and increment step number."""
        self.step_number += 1
        self.current_step = self.step_number

        record = ToolExecutionRecord(
            tool_name=tool_name,
            arguments=arguments,
            status=status if status in {"success", "error", "timeout", "rejected"} else "error",
            compact_observation=compact_observation,
            duration_seconds=duration_seconds,
        )
        self.tool_history.append(record)

        if self.step_number >= self.max_steps:
            self.is_finished = True

    def record_step(
        self,
        action: Any,
        observation: Dict[str, Any],
        success: bool,
        duration: float,
    ) -> None:
        """Backward-compatible step recording for legacy callers."""
        tool_name = getattr(action, "action", getattr(action, "tool_name", "unknown"))
        args = getattr(action, "arguments", getattr(action, "tool_input", {}))

        status: Any = "success" if success else "error"
        self.record_tool_call(
            tool_name=tool_name,
            arguments=args,
            status=status,
            compact_observation=observation,
            duration_seconds=duration,
        )

        obs = StepObservation(
            step_number=self.step_number,
            action=action if isinstance(action, AgentAction) else AgentAction(**action.model_dump()),
            observation=observation,
            success=success,
            execution_time_seconds=duration,
        )
        self.trajectory.append(obs)

        if tool_name in {"final_answer", "ask_user", "refuse"}:
            self.is_finished = True
            if tool_name == "final_answer":
                self.final_status = "success"
            elif tool_name == "ask_user":
                self.final_status = "partial"
            elif tool_name == "refuse":
                self.final_status = "refused"

    def add_sources(self, sources: List[Dict[str, Any]]) -> None:
        """Append retrieved sources/citations ensuring deduplication by chunk_id or source_id."""
        existing_ids = {
            s.get("chunk_id") or s.get("source_id")
            for s in self.retrieved_sources
            if s.get("chunk_id") or s.get("source_id")
        }
        for src in sources:
            cid = src.get("chunk_id") or src.get("source_id")
            if not cid or cid not in existing_ids:
                self.retrieved_sources.append(src)
                if cid:
                    existing_ids.add(cid)

    def get_summary(self) -> Dict[str, Any]:
        """Return execution summary statistics."""
        return {
            "request_id": self.request_id,
            "user_goal": self.user_goal,
            "steps": self.step_number,
            "max_steps": self.max_steps,
            "plan": self.plan,
            "tools_used": [r.tool_name for r in self.tool_history],
            "sources_count": len(self.retrieved_sources),
            "final_status": self.final_status,
            "finished": self.is_finished,
        }

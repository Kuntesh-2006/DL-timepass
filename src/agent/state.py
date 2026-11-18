"""Agent execution state tracker with hard step limit (Rule 8)."""

from typing import Any, Dict, List
from src.agent.schemas import AgentAction, StepObservation


class AgentState:
    """Tracks reasoning steps, tool outputs, and enforces maximum step limit."""

    def __init__(self, query: str, max_steps: int = 5):
        self.query = query
        self.max_steps = max_steps
        self.current_step = 0
        self.is_finished = False
        self.trajectory: List[StepObservation] = []

    def can_continue(self) -> bool:
        """Check if agent can perform another step without exceeding limit."""
        return (not self.is_finished) and (self.current_step < self.max_steps)

    def record_step(
        self,
        action: AgentAction,
        observation: Dict[str, Any],
        success: bool,
        duration: float,
    ):
        """Append a completed step to the trajectory and increment step counter."""
        self.current_step += 1
        obs = StepObservation(
            step_number=self.current_step,
            action=action,
            observation=observation,
            success=success,
            execution_time_seconds=duration,
        )
        self.trajectory.append(obs)
        if self.current_step >= self.max_steps or action.tool_name == "final_answer":
            self.is_finished = True

    def get_summary(self) -> Dict[str, Any]:
        """Return execution summary statistics."""
        return {
            "query": self.query,
            "steps": self.current_step,
            "max_steps": self.max_steps,
            "tools_used": [s.action.tool_name for s in self.trajectory if s.action.tool_name != "final_answer"],
            "finished": self.is_finished,
        }

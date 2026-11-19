"""Agent controller and tool orchestration package (Phase 10 / Rule 8).

Exports:
- ReActPlanner: Controller executing Reason+Act loop around the scratch model.
- ToolRouter: Dispatcher with allowlisting and hard timeout limits.
- ActionProtocol: Schema-validated action model.
- AgentAction, StepObservation: Backward-compatible action and observation adapters.
- AgentResponse, AgentStateModel, VerificationResult: Response and verification schemas.
- AgentState, SessionMemory: Execution state and PII-redacted multi-turn session tracking.
- OutputVerifier: Independent arithmetic and citation verification.
- JSONRepairAndValidateLayer: Model output repair and validation layer.
"""

from src.agent.planner import JSONRepairAndValidateLayer, ReActPlanner
from src.agent.router import ToolRouter
from src.agent.schemas import (
    ActionProtocol,
    AgentAction,
    AgentResponse,
    AgentStateModel,
    FinalStatus,
    RequestCategory,
    StepObservation,
    ToolExecutionRecord,
    VerificationResult,
)
from src.agent.state import AgentState, SessionMemory
from src.agent.verifier import OutputVerifier

__all__ = [
    "ActionProtocol",
    "AgentAction",
    "AgentResponse",
    "AgentState",
    "AgentStateModel",
    "FinalStatus",
    "JSONRepairAndValidateLayer",
    "OutputVerifier",
    "ReActPlanner",
    "RequestCategory",
    "SessionMemory",
    "StepObservation",
    "ToolExecutionRecord",
    "ToolRouter",
    "VerificationResult",
]

"""Tool invocation router with timeout guards and allowlisting (Rule 8)."""

import time
from typing import Any, Dict
from src.agent.schemas import AgentAction


class ToolRouter:
    """Dispatches schema-validated actions to registered tool instances."""

    def __init__(self, timeout_seconds: float = 5.0):
        self.timeout_seconds = timeout_seconds
        self.registry: Dict[str, Any] = {}

    def register_tool(self, name: str, tool_instance: Any):
        """Register an allowlisted tool instance."""
        self.registry[name] = tool_instance

    def execute(self, action: AgentAction) -> Dict[str, Any]:
        """Execute an action against the registered tools with error containment."""
        tool_name = action.tool_name

        if tool_name == "final_answer":
            return {"success": True, "answer": action.tool_input.get("answer", "")}

        if tool_name not in self.registry:
            return {"success": False, "error": f"Tool '{tool_name}' is not in allowlisted registry"}

        tool = self.registry[tool_name]
        start_time = time.time()

        try:
            # Safe call with keyword unpacking
            if hasattr(tool, "run"):
                result = tool.run(**action.tool_input)
            elif callable(tool):
                result = tool(**action.tool_input)
            else:
                return {"success": False, "error": f"Tool '{tool_name}' has no executable interface"}

            elapsed = time.time() - start_time
            if elapsed > self.timeout_seconds:
                return {"success": False, "error": f"Tool execution timed out ({elapsed:.2f}s > {self.timeout_seconds}s)"}

            return result
        except Exception as e:
            return {"success": False, "error": f"Tool execution error: {str(e)}"}

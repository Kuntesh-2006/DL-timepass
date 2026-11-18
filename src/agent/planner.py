"""ReAct agent planning loop with maximum 5 steps and schema enforcement (Rule 8)."""

import time
from typing import Any, Dict, Optional
from src.agent.router import ToolRouter
from src.agent.schemas import AgentAction, AgentResponse
from src.agent.state import AgentState


class ReActPlanner:
    """Orchestrates ReAct (Reason + Act) loop with hard step and safety limits."""

    def __init__(self, router: ToolRouter, max_steps: int = 5):
        self.router = router
        self.max_steps = max_steps

    def run(self, query: str, prompt_policy_fn: Optional[Any] = None) -> AgentResponse:
        """Execute the planning and tool invocation loop."""
        state = AgentState(query=query, max_steps=self.max_steps)
        final_answer = ""
        citations = []

        while state.can_continue():
            # In production, prompt_policy_fn prompts the compact student model.
            # Here we provide a robust deterministic rule-based controller as placeholder/baseline:
            step_idx = state.current_step

            # Detect arithmetic calculation intent
            if ("calculate" in query.lower() or "compute" in query.lower() or "+" in query or "*" in query or "/" in query) and step_idx == 0:
                # Extract math expression heuristic
                import re
                expr_match = re.search(r"[\d\.\s\+\-\*\/\(\)\^]+", query)
                expr = expr_match.group(0).strip() if expr_match else "1 + 1"
                action = AgentAction(
                    tool_name="calculator_tool",
                    tool_input={"expression": expr},
                    thought=f"Need to compute numerical value for expression: {expr}",
                )
            # Detect retrieval intent
            elif ("what is" in query.lower() or "explain" in query.lower() or "define" in query.lower()) and step_idx == 0:
                action = AgentAction(
                    tool_name="retrieval_tool",
                    tool_input={"query": query},
                    thought=f"Retrieve textbook passages regarding: {query}",
                )
            else:
                # Terminate with final answer
                obs_summary = " ".join([str(s.observation) for s in state.trajectory])
                action = AgentAction(
                    tool_name="final_answer",
                    tool_input={"answer": f"Processed query '{query}'. Observations: {obs_summary}"},
                    thought="All necessary information collected to synthesize response.",
                )

            start_t = time.time()
            observation = self.router.execute(action)
            duration = time.time() - start_t

            success = observation.get("success", True)
            state.record_step(action, observation, success, duration)

            if action.tool_name == "retrieval_tool" and success:
                citations.extend(observation.get("results", []))

            if action.tool_name == "final_answer":
                final_answer = observation.get("answer", action.tool_input.get("answer", ""))
                break

        if not final_answer:
            final_answer = f"Completed {state.current_step} steps. Synthesis based on available tools."

        tools_used = [s.action.tool_name for s in state.trajectory if s.action.tool_name != "final_answer"]

        return AgentResponse(
            answer=final_answer,
            steps_taken=state.current_step,
            tools_used=tools_used,
            citations=citations,
            confidence=0.95 if state.trajectory else 0.70,
        )

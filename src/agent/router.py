"""Tool invocation router with timeout guards, allowlisting, and schema validation (Phase 10 / Rule 8).

Ensures:
1. Tool allowlisting before dispatch.
2. Argument validation against tool-specific Pydantic schemas.
3. Timeout protection using ThreadPoolExecutor.
4. Error containment (structured error response, never crashes).
5. Pre-registered standard tools for seamless initialization.
"""

from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError
import inspect
import logging
import time
from typing import Any, Dict, Optional

logger = logging.getLogger(__name__)

from src.agent.schemas import ActionProtocol, AgentAction
from src.safety.validation import validate_tool_call, ALLOWED_TOOLS
from src.tools.retrieve_course_material import RetrieveCourseMaterialTool
from src.tools.calculate_metric import CalculateMetricTool
from src.tools.analyse_small_csv import AnalyseSmallCSVTool
from src.tools.query_course_db import QueryCourseDBTool

ALIAS_MAP = {
    "retrieval_tool": "retrieve_course_material",
    "retrieve_course_material": "retrieval_tool",
    "calculator_tool": "calculate_metric",
    "calculate_metric": "calculator_tool",
    "csv_tool": "analyse_small_csv",
    "analyse_small_csv": "csv_tool",
    "sql_tool": "query_course_db",
    "query_course_db": "sql_tool",
}


class ToolRouter:
    """Dispatches schema-validated actions to registered tool instances with hard timeout limits."""

    def __init__(self, timeout_seconds: float = 5.0, register_defaults: bool = True):
        self.timeout_seconds = timeout_seconds
        self.registry: Dict[str, Any] = {}

        if register_defaults:
            self._register_default_tools()

    def _register_default_tools(self) -> None:
        """Register the four core Phase 9 tools and standard aliases."""
        try:
            calc_tool = CalculateMetricTool()
            csv_tool = AnalyseSmallCSVTool()
            db_tool = QueryCourseDBTool()
            retrieval_tool = RetrieveCourseMaterialTool()

            self.register_tool("calculate_metric", calc_tool)
            self.register_tool("analyse_small_csv", csv_tool)
            self.register_tool("query_course_db", db_tool)
            self.register_tool("retrieve_course_material", retrieval_tool)
        except Exception:
            pass

    def register_tool(self, name: str, tool_instance: Any) -> None:
        """Register an allowlisted tool instance and synchronize registered aliases."""
        self.registry[name] = tool_instance
        alias = ALIAS_MAP.get(name)
        if alias:
            self.registry[alias] = tool_instance

    def execute(self, action: Any) -> Dict[str, Any]:
        """Execute an action against registered tools with strict pre-validation and timeout."""
        # Normalize action and arguments
        tool_name = getattr(action, "action", getattr(action, "tool_name", str(action)))
        arguments = getattr(action, "arguments", getattr(action, "tool_input", {}))

        # Handle terminal pseudo-actions
        if tool_name == "final_answer":
            ans = arguments.get("answer", "") if isinstance(arguments, dict) else str(arguments)
            return {"success": True, "answer": ans, "terminal": True}

        if tool_name == "ask_user":
            prompt = arguments.get("prompt", arguments.get("question", "Clarification needed.")) if isinstance(arguments, dict) else str(arguments)
            return {"success": True, "prompt": prompt, "needs_user_input": True, "terminal": True}

        if tool_name == "refuse":
            reason = arguments.get("reason", "Request refused by safety policy.") if isinstance(arguments, dict) else str(arguments)
            return {"success": True, "refusal_reason": reason, "terminal": True}

        # 1. Allowlist and Schema Validation BEFORE tool runs
        is_valid, validated_args, val_msg = validate_tool_call(tool_name, arguments)
        if not is_valid:
            return {
                "success": False,
                "error": f"Tool pre-execution validation failed: {val_msg}",
                "validation_failed": True,
            }

        # 2. Check registry
        if tool_name not in self.registry:
            return {
                "success": False,
                "error": f"Tool '{tool_name}' is allowlisted but not initialized in router registry.",
            }

        tool = self.registry[tool_name]
        func = getattr(tool, "run", tool if callable(tool) else None)
        if func is None:
            return {
                "success": False,
                "error": f"Tool '{tool_name}' has no runnable interface.",
            }

        # 3. Dynamic parameter adaptation (filter to target function signature if no **kwargs)
        try:
            sig = inspect.signature(func)
            accepts_var_keyword = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
            if accepts_var_keyword:
                adapted_args = dict(validated_args)
            else:
                adapted_args = {k: v for k, v in validated_args.items() if k in sig.parameters}
        except (ValueError, TypeError):
            accepts_var_keyword = True
            adapted_args = dict(validated_args)

        logger.info(
            "Tool '%s' parameter adaptation: original_arguments=%s, adapted_arguments=%s",
            tool_name,
            validated_args,
            adapted_args,
        )

        # 4. Re-validate arguments against tool schema AFTER any adaptation
        is_revalid, revalidated_args, reval_msg = validate_tool_call(tool_name, adapted_args)
        if not is_revalid:
            logger.warning(
                "Tool '%s' post-adaptation validation failed: %s (original=%s, adapted=%s)",
                tool_name,
                reval_msg,
                validated_args,
                adapted_args,
            )
            return {
                "success": False,
                "error": f"Tool post-adaptation validation failed: {reval_msg}",
                "validation_failed": True,
                "original_arguments": validated_args,
                "adapted_arguments": adapted_args,
            }

        if not accepts_var_keyword:
            call_args = {k: v for k, v in revalidated_args.items() if k in sig.parameters}
        else:
            call_args = revalidated_args

        start_time = time.time()

        # 5. Execution wrapper with timeout guard
        def _invoke():
            return func(**call_args)

        try:
            with ThreadPoolExecutor(max_workers=1) as executor:
                future = executor.submit(_invoke)
                result = future.result(timeout=self.timeout_seconds)

            elapsed = time.time() - start_time
            if not isinstance(result, dict):
                result = {"result": result}
            result.setdefault("success", True)
            result["execution_time_seconds"] = round(elapsed, 4)
            return result

        except FuturesTimeoutError:
            elapsed = time.time() - start_time
            return {
                "success": False,
                "error": f"Tool '{tool_name}' timed out ({elapsed:.2f}s > {self.timeout_seconds}s limit).",
                "timed_out": True,
                "execution_time_seconds": round(elapsed, 4),
            }
        except Exception as e:
            elapsed = time.time() - start_time
            return {
                "success": False,
                "error": f"Tool '{tool_name}' execution error: {str(e)}",
                "execution_time_seconds": round(elapsed, 4),
            }

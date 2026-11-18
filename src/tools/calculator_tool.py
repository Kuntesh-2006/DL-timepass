"""Secure AST-based calculator tool (Rule 8: Zero raw eval/exec)."""

import ast
import math
import operator
from typing import Any, Dict


class CalculatorTool:
    """Safe arithmetic calculator evaluating expressions via AST walking.

    Rule 8: No arbitrary code execution. Disallow __import__, builtins, and variables.
    """

    ALLOWED_OPERATORS = {
        ast.Add: operator.add,
        ast.Sub: operator.sub,
        ast.Mult: operator.mul,
        ast.Div: operator.truediv,
        ast.Pow: operator.pow,
        ast.Mod: operator.mod,
        ast.USub: operator.neg,
        ast.UAdd: operator.pos,
    }

    ALLOWED_FUNCTIONS = {
        "sqrt": math.sqrt,
        "log": math.log,
        "log2": math.log2,
        "log10": math.log10,
        "exp": math.exp,
        "sin": math.sin,
        "cos": math.cos,
        "abs": abs,
        "round": round,
    }

    ALLOWED_CONSTANTS = {
        "pi": math.pi,
        "e": math.e,
    }

    def __init__(self, max_expression_length: int = 200):
        self.max_expression_length = max_expression_length

    def _eval_node(self, node: ast.AST) -> float:
        if isinstance(node, ast.Constant):
            if isinstance(node.value, (int, float)):
                return float(node.value)
            raise ValueError(f"Unsupported constant type: {type(node.value)}")

        if isinstance(node, ast.BinOp):
            op_type = type(node.op)
            if op_type not in self.ALLOWED_OPERATORS:
                raise ValueError(f"Disallowed binary operator: {op_type.__name__}")
            left = self._eval_node(node.left)
            right = self._eval_node(node.right)
            if op_type == ast.Pow and abs(right) > 100:
                raise ValueError("Exponent too large")
            return self.ALLOWED_OPERATORS[op_type](left, right)

        if isinstance(node, ast.UnaryOp):
            op_type = type(node.op)
            if op_type not in self.ALLOWED_OPERATORS:
                raise ValueError(f"Disallowed unary operator: {op_type.__name__}")
            operand = self._eval_node(node.operand)
            return self.ALLOWED_OPERATORS[op_type](operand)

        if isinstance(node, ast.Name):
            if node.id in self.ALLOWED_CONSTANTS:
                return float(self.ALLOWED_CONSTANTS[node.id])
            raise ValueError(f"Undefined or disallowed variable: {node.id}")

        if isinstance(node, ast.Call):
            if not isinstance(node.func, ast.Name) or node.func.id not in self.ALLOWED_FUNCTIONS:
                raise ValueError(f"Disallowed function call: {getattr(node.func, 'id', 'unknown')}")
            func = self.ALLOWED_FUNCTIONS[node.func.id]
            args = [self._eval_node(arg) for arg in node.args]
            return float(func(*args))

        raise ValueError(f"Unsupported AST node expression: {type(node).__name__}")

    def run(self, expression: str) -> Dict[str, Any]:
        """Parse and evaluate mathematical expression securely."""
        if not expression or len(expression) > self.max_expression_length:
            return {"success": False, "error": "Expression empty or exceeds maximum length"}

        try:
            tree = ast.parse(expression.strip(), mode="eval")
            result = self._eval_node(tree.body)
            return {"success": True, "result": result, "expression": expression}
        except Exception as e:
            return {"success": False, "error": str(e), "expression": expression}

"""Tool registry. A tool is a Python callable plus a JSON schema the model sees.
Keeping the registry explicit (rather than auto-exposing arbitrary functions)
is a deliberate security and reviewability choice for a shared platform.
"""
from __future__ import annotations

import ast
import operator
from dataclasses import dataclass
from typing import Any, Callable

from ..providers.base import ToolSpec


@dataclass
class Tool:
    spec: ToolSpec
    func: Callable[..., str]


class ToolRegistry:
    def __init__(self) -> None:
        self._tools: dict[str, Tool] = {}

    def register(self, name: str, description: str, parameters: dict):
        def deco(func: Callable[..., str]) -> Callable[..., str]:
            self._tools[name] = Tool(ToolSpec(name, description, parameters), func)
            return func
        return deco

    def add(self, name: str, description: str, parameters: dict, func: Callable[..., str]) -> None:
        self._tools[name] = Tool(ToolSpec(name, description, parameters), func)

    def specs(self) -> list[ToolSpec]:
        return [t.spec for t in self._tools.values()]

    def call(self, name: str, arguments: dict[str, Any]) -> str:
        if name not in self._tools:
            return f"ERROR: unknown tool '{name}'"
        try:
            return self._tools[name].func(**arguments)
        except Exception as exc:  # tools must fail soft so the loop can recover
            return f"ERROR calling {name}: {exc}"


# ---- a couple of safe sample tools -------------------------------------
_OPS = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
    ast.Div: operator.truediv, ast.Pow: operator.pow, ast.USub: operator.neg,
}


def _safe_eval(node: ast.AST) -> float:
    if isinstance(node, ast.Expression):
        return _safe_eval(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_safe_eval(node.left), _safe_eval(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_safe_eval(node.operand))
    raise ValueError("unsupported expression")


def calculator(expression: str) -> str:
    """Evaluate arithmetic safely (no eval, no names)."""
    tree = ast.parse(expression, mode="eval")
    return str(_safe_eval(tree))


def make_search_tool(store) -> Callable[..., str]:
    """Bind a retrieval store to a 'search_docs' tool."""
    def search_docs(query: str) -> str:
        hits = store.search(query, k=3, rerank=True)
        if not hits:
            return "No documents found."
        return "\n".join(f"- {h.chunk.text}" for h in hits)
    return search_docs

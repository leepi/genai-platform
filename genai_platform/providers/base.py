"""Common types and the provider protocol every model backend implements.

The point of this layer is that the rest of the platform never imports a vendor
SDK directly. Orchestration, retrieval, evals and guardrails all speak in terms
of these neutral types, so swapping GPT for Claude for an open-weights model is a
config change, not a rewrite.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Iterator, Protocol, runtime_checkable


@dataclass
class ToolSpec:
    """Vendor-neutral description of a callable tool the model may invoke."""
    name: str
    description: str
    parameters: dict[str, Any]  # JSON schema


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: dict[str, Any]


@dataclass
class Message:
    role: str  # "system" | "user" | "assistant" | "tool"
    content: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    tool_call_id: str | None = None  # set when role == "tool"
    name: str | None = None


@dataclass
class Usage:
    input_tokens: int = 0
    output_tokens: int = 0


@dataclass
class LLMResponse:
    text: str
    tool_calls: list[ToolCall]
    usage: Usage
    model: str
    raw: Any = None


@runtime_checkable
class LLMProvider(Protocol):
    """Every backend (mock, OpenAI, Anthropic, vLLM, Bedrock...) implements this."""
    name: str

    def complete(
        self,
        messages: list[Message],
        tools: list[ToolSpec] | None = None,
        temperature: float = 0.0,
        max_tokens: int = 1024,
    ) -> LLMResponse:
        ...

    def stream_complete(
        self,
        messages: list[Message],
        temperature: float = 0.0,
        max_tokens: int = 1024,
    ) -> Iterator[str]:
        """Yield text deltas for a final (non-tool) answer. Used by the agent's
        streaming path so the UI can render tokens as they arrive."""
        ...

    def embed(self, texts: list[str]) -> list[list[float]]:
        ...

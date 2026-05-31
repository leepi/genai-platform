"""Minimal but real tracing: nested spans, latency per span, token usage and
USD cost rolled up per run, exportable as JSON. This is the backbone of agent
observability and per-team cost attribution - the thing that turns 'the agent
is slow/expensive' into a specific span you can point at.
"""
from __future__ import annotations

import json
import time
import uuid
from contextlib import contextmanager
from dataclasses import dataclass, field

# USD per 1M tokens, keyed by model id. Keep current from provider pricing.
PRICING: dict[str, tuple[float, float]] = {
    "gpt-4o": (2.50, 10.0),
    "gpt-4o-mini": (0.15, 0.60),
    "claude-3-5-sonnet-latest": (3.0, 15.0),
    "claude-3-5-haiku-latest": (0.80, 4.0),
    "mock-1": (0.0, 0.0),
}


def cost_usd(model: str, input_tokens: int, output_tokens: int) -> float:
    cin, cout = PRICING.get(model, (0.0, 0.0))
    return round(input_tokens / 1e6 * cin + output_tokens / 1e6 * cout, 6)


@dataclass
class Span:
    name: str
    span_id: str
    parent_id: str | None
    start: float
    end: float | None = None
    attributes: dict = field(default_factory=dict)

    @property
    def duration_ms(self) -> float:
        return round(((self.end or time.perf_counter()) - self.start) * 1000, 2)


@dataclass
class Trace:
    trace_id: str
    tenant: str
    spans: list[Span] = field(default_factory=list)

    @property
    def total_cost_usd(self) -> float:
        return round(sum(s.attributes.get("cost_usd", 0.0) for s in self.spans), 6)

    @property
    def total_latency_ms(self) -> float:
        roots = [s for s in self.spans if s.parent_id is None]
        return round(sum(s.duration_ms for s in roots), 2)

    @property
    def total_tokens(self) -> int:
        return sum(
            s.attributes.get("input_tokens", 0) + s.attributes.get("output_tokens", 0)
            for s in self.spans
        )

    def to_dict(self) -> dict:
        return {
            "trace_id": self.trace_id,
            "tenant": self.tenant,
            "total_cost_usd": self.total_cost_usd,
            "total_latency_ms": self.total_latency_ms,
            "total_tokens": self.total_tokens,
            "spans": [
                {
                    "name": s.name,
                    "span_id": s.span_id,
                    "parent_id": s.parent_id,
                    "duration_ms": s.duration_ms,
                    "attributes": s.attributes,
                }
                for s in self.spans
            ],
        }

    def to_json(self, indent: int = 2) -> str:
        return json.dumps(self.to_dict(), indent=indent)


class Tracer:
    def __init__(self, tenant: str = "default") -> None:
        self.trace = Trace(trace_id=str(uuid.uuid4())[:12], tenant=tenant)
        self._stack: list[str] = []

    @contextmanager
    def span(self, name: str, **attributes):
        s = Span(
            name=name,
            span_id=str(uuid.uuid4())[:8],
            parent_id=self._stack[-1] if self._stack else None,
            start=time.perf_counter(),
            attributes=dict(attributes),
        )
        self.trace.spans.append(s)
        self._stack.append(s.span_id)
        try:
            yield s
        finally:
            s.end = time.perf_counter()
            self._stack.pop()

    def record_llm(self, span: Span, model: str, input_tokens: int, output_tokens: int) -> None:
        span.attributes["model"] = model
        span.attributes["input_tokens"] = input_tokens
        span.attributes["output_tokens"] = output_tokens
        span.attributes["cost_usd"] = cost_usd(model, input_tokens, output_tokens)

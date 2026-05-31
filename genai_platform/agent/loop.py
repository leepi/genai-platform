"""The agent loop.

Deliberately a thin, readable loop rather than a framework: every step is
traced, tool calls are bounded, guardrails wrap the edges, and there is an
explicit step budget so a misbehaving plan cannot run away. This is the shape
you want when you have to debug an agent at 2am or explain its behavior in a
design review.

Loop: guard input -> [model -> (tool calls? execute : done)] up to max_steps
-> optional reflection pass -> guard output.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterator

from ..guardrails import Action, check_input, check_output
from ..observability import Tracer
from ..providers.base import LLMProvider, Message
from .tools import ToolRegistry


@dataclass
class AgentResult:
    answer: str
    steps: int
    tool_calls: list[tuple[str, dict]] = field(default_factory=list)
    blocked: bool = False
    block_reason: str | None = None


class Agent:
    def __init__(
        self,
        provider: LLMProvider,
        tools: ToolRegistry,
        tracer: Tracer,
        system_prompt: str = "You are a helpful, precise assistant. Use tools when needed.",
        max_steps: int = 6,
        reflect: bool = True,
    ) -> None:
        self.provider = provider
        self.tools = tools
        self.tracer = tracer
        self.system_prompt = system_prompt
        self.max_steps = max_steps
        self.reflect = reflect

    def run(self, task: str) -> AgentResult:
        with self.tracer.span("agent.run", task=task[:120]):
            guard = check_input(task)
            if guard.blocked:
                reason = "; ".join(f.detail for f in guard.findings if f.action == Action.BLOCK)
                return AgentResult("Request blocked by input guardrail.", 0,
                                   blocked=True, block_reason=reason)

            messages = [
                Message("system", self.system_prompt),
                Message("user", task),
            ]
            specs = self.tools.specs()
            calls: list[tuple[str, dict]] = []
            steps = 0

            while steps < self.max_steps:
                steps += 1
                with self.tracer.span(f"llm.step.{steps}") as sp:
                    resp = self.provider.complete(messages, tools=specs)
                    self.tracer.record_llm(
                        sp, resp.model, resp.usage.input_tokens, resp.usage.output_tokens
                    )

                if not resp.tool_calls:
                    answer = resp.text
                    break

                messages.append(Message("assistant", resp.text, tool_calls=resp.tool_calls))
                for tc in resp.tool_calls:
                    with self.tracer.span("tool.call", tool=tc.name, args=tc.arguments):
                        output = self.tools.call(tc.name, tc.arguments)
                    calls.append((tc.name, tc.arguments))
                    messages.append(
                        Message("tool", output, tool_call_id=tc.id, name=tc.name)
                    )
            else:
                answer = "Reached step budget without a final answer."

            if self.reflect and not guard.blocked:
                with self.tracer.span("reflect") as sp:
                    messages.append(Message("user",
                        "Review your answer for correctness and completeness, "
                        "then give the final answer only."))
                    refl = self.provider.complete(messages, tools=None)
                    self.tracer.record_llm(
                        sp, refl.model, refl.usage.input_tokens, refl.usage.output_tokens
                    )
                    if refl.text.strip():
                        answer = refl.text

            out_guard = check_output(answer)
            return AgentResult(out_guard.text, steps, tool_calls=calls)

    def stream(self, task: str) -> Iterator[dict]:
        """Run the agent, yielding live events for a streaming UI:
            {"type": "blocked", "reason": str}
            {"type": "span", "span": {...}}        # one per LLM step / tool call
            {"type": "token", "text": str}          # final answer deltas
            {"type": "result", "answer": str, "trace": {...}, "steps": int}
        Same logic as run(); the final answer is produced via stream_complete so
        tokens arrive incrementally.
        """
        with self.tracer.span("agent.run", task=task[:120]):
            guard = check_input(task)
            if guard.blocked:
                reason = "; ".join(f.detail for f in guard.findings if f.action == Action.BLOCK)
                yield {"type": "blocked", "reason": reason}
                return

            messages = [Message("system", self.system_prompt), Message("user", task)]
            specs = self.tools.specs()
            steps = 0
            emitted: set[str] = set()

            def drain_new_spans():
                for s in self.tracer.trace.spans:
                    if s.end is not None and s.span_id not in emitted:
                        emitted.add(s.span_id)
                        yield {
                            "type": "span",
                            "span": {
                                "name": s.name, "span_id": s.span_id, "parent_id": s.parent_id,
                                "duration_ms": s.duration_ms, "attributes": s.attributes,
                            },
                        }

            # Tool-gathering steps (non-streamed; may produce tool calls).
            while steps < self.max_steps:
                steps += 1
                with self.tracer.span(f"llm.step.{steps}") as sp:
                    resp = self.provider.complete(messages, tools=specs)
                    self.tracer.record_llm(sp, resp.model, resp.usage.input_tokens, resp.usage.output_tokens)
                yield from drain_new_spans()

                if not resp.tool_calls:
                    messages.append(Message("assistant", resp.text))
                    break

                messages.append(Message("assistant", resp.text, tool_calls=resp.tool_calls))
                for tc in resp.tool_calls:
                    with self.tracer.span("tool.call", tool=tc.name, args=tc.arguments):
                        output = self.tools.call(tc.name, tc.arguments)
                    messages.append(Message("tool", output, tool_call_id=tc.id, name=tc.name))
                    yield from drain_new_spans()

            # Final answer, streamed token by token.
            messages.append(Message("user", "Give the final answer only, clearly."))
            answer_parts: list[str] = []
            with self.tracer.span("answer.stream") as sp:
                model = getattr(self.provider, "model", "unknown")
                for delta in self.provider.stream_complete(messages):
                    answer_parts.append(delta)
                    yield {"type": "token", "text": delta}
                answer = check_output("".join(answer_parts)).text
                out_tokens = len(answer.split())
                self.tracer.record_llm(sp, model, 0, out_tokens)
            yield from drain_new_spans()

        # agent.run span now closed; emit it too.
        for s in self.tracer.trace.spans:
            if s.end is not None and s.span_id not in emitted:
                emitted.add(s.span_id)
                yield {
                    "type": "span",
                    "span": {
                        "name": s.name, "span_id": s.span_id, "parent_id": s.parent_id,
                        "duration_ms": s.duration_ms, "attributes": s.attributes,
                    },
                }
        yield {
            "type": "result",
            "answer": answer,
            "steps": steps,
            "trace": self.tracer.trace.to_dict(),
        }

"""A deterministic, dependency-free provider so the entire platform runs with
zero API keys. It is good enough to exercise tool-use loops, RAG and evals end
to end, and is also handy in CI where you do not want to spend tokens.

The heuristics here are intentionally simple. The contract that matters is the
shape of the responses, which is identical to the real providers.
"""
from __future__ import annotations

import hashlib
import math
import re
import uuid

from .base import LLMProvider, LLMResponse, Message, ToolCall, ToolSpec, Usage

_WORD = re.compile(r"[a-z0-9]+")


def _hash_embed(text: str, dim: int = 256) -> list[float]:
    """Deterministic bag-of-character-ngram embedding. Not semantic, but stable
    and good enough to demonstrate vector retrieval offline."""
    vec = [0.0] * dim
    tokens = _WORD.findall(text.lower())
    grams = tokens + [a + "_" + b for a, b in zip(tokens, tokens[1:])]
    for g in grams:
        h = int(hashlib.md5(g.encode()).hexdigest(), 16)
        vec[h % dim] += 1.0
    norm = math.sqrt(sum(v * v for v in vec)) or 1.0
    return [v / norm for v in vec]


class MockProvider:
    name = "mock"

    def __init__(self, model: str = "mock-1") -> None:
        self.model = model

    def complete(
        self,
        messages: list[Message],
        tools: list[ToolSpec] | None = None,
        temperature: float = 0.0,
        max_tokens: int = 1024,
    ) -> LLMResponse:
        tools = tools or []
        tool_names = {t.name for t in tools}
        last_user = next(
            (m.content for m in reversed(messages) if m.role == "user"), ""
        )
        already_called = any(m.role == "tool" for m in messages)
        in_tokens = sum(len(_WORD.findall(m.content)) for m in messages)

        # First pass: decide whether a tool is warranted.
        if not already_called and tool_names:
            calc = re.search(r"(-?\d+(?:\.\d+)?)\s*([+\-*/])\s*(-?\d+(?:\.\d+)?)", last_user)
            if "calculator" in tool_names and calc:
                return self._tool_response(
                    "calculator", {"expression": calc.group(0)}, in_tokens
                )
            if "search_docs" in tool_names and last_user.strip():
                return self._tool_response(
                    "search_docs", {"query": last_user.strip()}, in_tokens
                )

        # Second pass: synthesize a final answer from any tool output present.
        tool_outputs = [m.content for m in messages if m.role == "tool"]
        if "faithfulness grader" in last_user:
            return self._faithfulness_verdicts(last_user, in_tokens)
        if "Cite each claim with" in last_user and "Sources:" in last_user:
            return self._grounded_answer(last_user, in_tokens)
        if tool_outputs:
            answer = "Based on the tools I used: " + " | ".join(
                o[:240] for o in tool_outputs
            )
        else:
            answer = f"(mock) I received: {last_user[:160]}"
        return LLMResponse(
            text=answer,
            tool_calls=[],
            usage=Usage(in_tokens, len(_WORD.findall(answer))),
            model=self.model,
        )

    def _tool_response(self, name: str, args: dict, in_tokens: int) -> LLMResponse:
        return LLMResponse(
            text="",
            tool_calls=[ToolCall(id=str(uuid.uuid4())[:8], name=name, arguments=args)],
            usage=Usage(in_tokens, 8),
            model=self.model,
        )

    def _faithfulness_verdicts(self, prompt: str, in_tokens: int) -> LLMResponse:
        """Simulate a faithfulness grader: a sentence is SUPPORTED when most of
        its content words appear in the source block. Deterministic and offline;
        real providers do genuine entailment judgement from the same prompt."""
        body = prompt.split("Sources:", 1)[-1]
        src_part, _, sent_part = body.partition("Sentences:")
        src_terms = set(_WORD.findall(src_part.lower()))
        lines = []
        for line in sent_part.splitlines():
            m = re.match(r"\s*(\d+)\.\s*(.+)", line)
            if not m:
                continue
            n, sentence = m.group(1), m.group(2)
            terms = [w for w in _WORD.findall(sentence.lower()) if len(w) > 3]
            covered = sum(1 for w in terms if w in src_terms)
            ratio = covered / len(terms) if terms else 1.0
            lines.append(f"{n}: {'SUPPORTED' if ratio >= 0.6 else 'UNSUPPORTED'}")
        text = "\n".join(lines)
        return LLMResponse(text, [], Usage(in_tokens, len(lines)), self.model)

    def _grounded_answer(self, prompt: str, in_tokens: int) -> LLMResponse:
        """Build a plausible cited answer from the bracketed sources in the
        prompt. Real providers do this from the same instruction; this keeps the
        offline demo coherent."""
        sources: list[tuple[str, str]] = []
        for line in prompt.splitlines():
            m = re.match(r"\s*(\[\d+\])\s*\([^)]*\)\s*(.+)", line)
            if m:
                first = re.split(r"(?<=[.!?])\s", m.group(2).strip())[0]
                sources.append((m.group(1), first))
        if not sources:
            text = "The sources do not appear to cover this question."
        else:
            parts = [f"{snip} {marker}" for marker, snip in sources[:2]]
            text = " ".join(parts)
        return LLMResponse(text, [], Usage(in_tokens, len(_WORD.findall(text))), self.model)

    def embed(self, texts: list[str]) -> list[list[float]]:
        return [_hash_embed(t) for t in texts]

    def stream_complete(
        self,
        messages: list[Message],
        temperature: float = 0.0,
        max_tokens: int = 1024,
    ):
        """Simulate token streaming by chunking the synthesized answer. Real
        providers stream genuine deltas; this keeps the UX identical offline."""
        import time

        resp = self.complete(messages, tools=None, temperature=temperature, max_tokens=max_tokens)
        for word in resp.text.split(" "):
            time.sleep(0.02)
            yield word + " "


# Static type assurance during import.
_: LLMProvider = MockProvider()

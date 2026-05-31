"""Anthropic adapter. Imported lazily so the package works without the SDK
installed. Set ANTHROPIC_API_KEY to use it.

Note the differences this layer hides from callers: Anthropic takes the system
prompt as a top-level argument (not a message), uses content blocks for tool use
and tool results, and reports usage as input_tokens / output_tokens. The neutral
Message/LLMResponse types are identical to the OpenAI path.
"""
from __future__ import annotations

from .base import LLMResponse, Message, ToolCall, ToolSpec, Usage


class AnthropicProvider:
    name = "anthropic"

    def __init__(self, model: str = "claude-3-5-haiku-latest") -> None:
        import anthropic  # lazy import

        self.model = model
        self._client = anthropic.Anthropic()

    def _split(self, messages: list[Message]) -> tuple[str, list[dict]]:
        system = "\n".join(m.content for m in messages if m.role == "system")
        out: list[dict] = []
        for m in messages:
            if m.role == "system":
                continue
            if m.role == "tool":
                out.append(
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "tool_result",
                                "tool_use_id": m.tool_call_id,
                                "content": m.content,
                            }
                        ],
                    }
                )
            elif m.role == "assistant" and m.tool_calls:
                blocks: list[dict] = []
                if m.content:
                    blocks.append({"type": "text", "text": m.content})
                for tc in m.tool_calls:
                    blocks.append(
                        {"type": "tool_use", "id": tc.id, "name": tc.name, "input": tc.arguments}
                    )
                out.append({"role": "assistant", "content": blocks})
            else:
                out.append({"role": m.role, "content": m.content})
        return system, out

    def complete(
        self,
        messages: list[Message],
        tools: list[ToolSpec] | None = None,
        temperature: float = 0.0,
        max_tokens: int = 1024,
    ) -> LLMResponse:
        system, msgs = self._split(messages)
        kwargs: dict = {
            "model": self.model,
            "system": system,
            "messages": msgs,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if tools:
            kwargs["tools"] = [
                {"name": t.name, "description": t.description, "input_schema": t.parameters}
                for t in tools
            ]
        resp = self._client.messages.create(**kwargs)
        text = "".join(b.text for b in resp.content if b.type == "text")
        tool_calls = [
            ToolCall(id=b.id, name=b.name, arguments=b.input)
            for b in resp.content
            if b.type == "tool_use"
        ]
        usage = Usage(resp.usage.input_tokens, resp.usage.output_tokens)
        return LLMResponse(text, tool_calls, usage, self.model, resp)

    def embed(self, texts: list[str]) -> list[list[float]]:
        raise NotImplementedError(
            "Anthropic does not serve embeddings; route embeddings to OpenAI, "
            "Voyage, or a local model via the provider registry."
        )

    def stream_complete(self, messages, temperature: float = 0.0, max_tokens: int = 1024):
        system, msgs = self._split(messages)
        with self._client.messages.stream(
            model=self.model,
            system=system,
            messages=msgs,
            temperature=temperature,
            max_tokens=max_tokens,
        ) as stream:
            for text in stream.text_stream:
                yield text

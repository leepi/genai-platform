"""Pick a provider from the environment. Defaults to the offline mock so the
project runs immediately. Set GENAI_PROVIDER=openai|anthropic plus the matching
API key to use a real model.
"""
from __future__ import annotations

import os

from .providers.base import LLMProvider
from .providers.mock import MockProvider


def get_provider() -> LLMProvider:
    choice = os.getenv("GENAI_PROVIDER", "mock").lower()
    if choice == "openai":
        from .providers.openai_provider import OpenAIProvider
        return OpenAIProvider(os.getenv("OPENAI_MODEL", "gpt-4o-mini"))
    if choice == "anthropic":
        from .providers.anthropic_provider import AnthropicProvider
        return AnthropicProvider(os.getenv("ANTHROPIC_MODEL", "claude-3-5-haiku-latest"))
    return MockProvider()


def get_embed_provider() -> LLMProvider:
    """Embeddings can be routed independently of generation (e.g. generate on
    Anthropic, embed on OpenAI). Mock embeds work fully offline."""
    choice = os.getenv("GENAI_EMBED_PROVIDER", os.getenv("GENAI_PROVIDER", "mock")).lower()
    if choice == "openai":
        from .providers.openai_provider import OpenAIProvider
        return OpenAIProvider()
    return MockProvider()


def store_backend() -> str:
    return os.getenv("GENAI_STORE", "memory").lower()


def get_store(provider: LLMProvider | None = None):
    """Return the configured retriever. Defaults to the in-memory HybridStore so
    the platform runs offline; GENAI_STORE=pgvector returns a Postgres-backed
    store with the same add()/search() interface."""
    provider = provider or get_embed_provider()
    if store_backend() == "pgvector":
        from .retrieval.pgvector_store import PgVectorStore
        return PgVectorStore(provider)
    from .retrieval import HybridStore
    return HybridStore(provider)

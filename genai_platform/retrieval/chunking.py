"""Chunking. Naive fixed-size splitting is the classic 'simplistic embedding
strategy' that hurts retrieval: it severs sentences and destroys local context.
This module offers a sentence-aware splitter with token-budgeted windows and
overlap, which is a saner default for prose and docs.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

_SENT = re.compile(r"(?<=[.!?])\s+")


@dataclass
class Chunk:
    doc_id: str
    chunk_id: str
    text: str
    metadata: dict


def _approx_tokens(text: str) -> int:
    # Cheap heuristic: ~0.75 words per token. Replace with a real tokenizer
    # (tiktoken / the provider's tokenizer) in production.
    return max(1, int(len(text.split()) / 0.75))


def chunk_document(
    doc_id: str,
    text: str,
    target_tokens: int = 220,
    overlap_sentences: int = 1,
    metadata: dict | None = None,
) -> list[Chunk]:
    metadata = metadata or {}
    sentences = [s.strip() for s in _SENT.split(text.strip()) if s.strip()]
    chunks: list[Chunk] = []
    cur: list[str] = []
    cur_tokens = 0
    idx = 0

    def flush() -> None:
        nonlocal cur, cur_tokens, idx
        if not cur:
            return
        chunks.append(
            Chunk(doc_id, f"{doc_id}::{idx}", " ".join(cur), dict(metadata))
        )
        idx += 1

    for sent in sentences:
        t = _approx_tokens(sent)
        if cur_tokens + t > target_tokens and cur:
            flush()
            cur = cur[-overlap_sentences:] if overlap_sentences else []
            cur_tokens = sum(_approx_tokens(s) for s in cur)
        cur.append(sent)
        cur_tokens += t
    flush()
    return chunks

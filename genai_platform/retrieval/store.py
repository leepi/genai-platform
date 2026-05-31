"""A dependency-free hybrid retriever.

Production systems would push dense vectors into a real vector DB (pgvector,
Pinecone, OpenSearch, ...) and BM25 into a lexical engine. The interesting,
portable parts are the same here: lexical and dense each catch what the other
misses, Reciprocal Rank Fusion combines them without score-scale headaches, and
an optional rerank pass tightens precision at the top.
"""
from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass

from ..providers.base import LLMProvider
from .chunking import Chunk

_WORD = re.compile(r"[a-z0-9]+")


def _tok(text: str) -> list[str]:
    return _WORD.findall(text.lower())


@dataclass
class Hit:
    chunk: Chunk
    score: float
    lexical_rank: int | None = None
    dense_rank: int | None = None


class HybridStore:
    def __init__(self, provider: LLMProvider) -> None:
        self._provider = provider
        self._chunks: list[Chunk] = []
        self._vectors: list[list[float]] = []
        self._doc_tokens: list[list[str]] = []
        self._df: Counter[str] = Counter()
        self._avg_len: float = 0.0

    # ---- indexing -------------------------------------------------------
    def add(self, chunks: list[Chunk]) -> None:
        if not chunks:
            return
        vectors = self._provider.embed([c.text for c in chunks])
        for c, v in zip(chunks, vectors):
            toks = _tok(c.text)
            self._chunks.append(c)
            self._vectors.append(v)
            self._doc_tokens.append(toks)
            for term in set(toks):
                self._df[term] += 1
        lengths = [len(t) for t in self._doc_tokens]
        self._avg_len = sum(lengths) / len(lengths)

    # ---- scoring --------------------------------------------------------
    def _bm25(self, query: str, k1: float = 1.5, b: float = 0.75) -> list[float]:
        q_terms = _tok(query)
        n = len(self._chunks)
        scores = [0.0] * n
        for i, toks in enumerate(self._doc_tokens):
            tf = Counter(toks)
            dl = len(toks) or 1
            s = 0.0
            for term in q_terms:
                if term not in tf:
                    continue
                idf = math.log(1 + (n - self._df[term] + 0.5) / (self._df[term] + 0.5))
                denom = tf[term] + k1 * (1 - b + b * dl / self._avg_len)
                s += idf * (tf[term] * (k1 + 1)) / denom
            scores[i] = s
        return scores

    def _dense(self, query: str) -> list[float]:
        q = self._provider.embed([query])[0]
        return [sum(a * b for a, b in zip(q, v)) for v in self._vectors]

    @staticmethod
    def _rank_order(scores: list[float]) -> list[int]:
        return sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)

    def search(
        self,
        query: str,
        k: int = 5,
        rrf_k: int = 60,
        rerank: bool = False,
    ) -> list[Hit]:
        if not self._chunks:
            return []
        lexical = self._rank_order(self._bm25(query))
        dense = self._rank_order(self._dense(query))
        lex_rank = {idx: r for r, idx in enumerate(lexical)}
        den_rank = {idx: r for r, idx in enumerate(dense)}

        fused: dict[int, float] = defaultdict(float)
        for idx in range(len(self._chunks)):
            if idx in lex_rank:
                fused[idx] += 1 / (rrf_k + lex_rank[idx])
            if idx in den_rank:
                fused[idx] += 1 / (rrf_k + den_rank[idx])

        ranked = sorted(fused.items(), key=lambda x: x[1], reverse=True)
        pool = ranked[: max(k * 3, k)] if rerank else ranked[:k]
        hits = [
            Hit(self._chunks[i], round(s, 6), lex_rank.get(i), den_rank.get(i))
            for i, s in pool
        ]
        if rerank:
            hits = self._rerank(query, hits)[:k]
        return hits

    def _rerank(self, query: str, hits: list[Hit]) -> list[Hit]:
        """Lightweight lexical-overlap reranker. Swap for a cross-encoder or a
        provider rerank endpoint in production; the interface is unchanged."""
        q = set(_tok(query))
        for h in hits:
            overlap = len(q & set(_tok(h.chunk.text)))
            h.score = round(h.score + 0.001 * overlap, 6)
        return sorted(hits, key=lambda h: h.score, reverse=True)

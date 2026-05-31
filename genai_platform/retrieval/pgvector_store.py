"""A Postgres-backed hybrid retriever: pgvector for dense similarity and
Postgres full-text search (tsvector + ts_rank) for the lexical signal, fused
with Reciprocal Rank Fusion. It implements the same add()/search() surface as
the in-memory HybridStore, so the rest of the platform does not change when you
switch GENAI_STORE=pgvector.

psycopg is imported lazily so the package still works offline without it. The
connection is opened on first use, so constructing the store never requires a
live database.
"""
from __future__ import annotations

import json

from ..providers.base import LLMProvider
from .chunking import Chunk
from .store import Hit


def _vec_literal(v: list[float]) -> str:
    return "[" + ",".join(f"{x:.8f}" for x in v) + "]"


SCHEMA = """
CREATE EXTENSION IF NOT EXISTS vector;
CREATE TABLE IF NOT EXISTS chunks (
    id          BIGSERIAL PRIMARY KEY,
    doc_id      TEXT NOT NULL,
    chunk_id    TEXT UNIQUE NOT NULL,
    text        TEXT NOT NULL,
    metadata    JSONB NOT NULL DEFAULT '{{}}',
    embedding   vector({dim}),
    tsv         tsvector GENERATED ALWAYS AS (to_tsvector('english', text)) STORED
);
CREATE INDEX IF NOT EXISTS chunks_tsv_idx ON chunks USING GIN (tsv);
CREATE INDEX IF NOT EXISTS chunks_div_idx ON chunks ((metadata->>'division'));
"""


class PgVectorStore:
    def __init__(self, provider: LLMProvider, dsn: str | None = None) -> None:
        self._provider = provider
        self._dsn = dsn or self._dsn_from_env()
        self._conn = None
        self._dim: int | None = None

    @staticmethod
    def _dsn_from_env() -> str:
        import os
        if os.getenv("GENAI_PG_DSN"):
            return os.environ["GENAI_PG_DSN"]
        return (
            f"host={os.getenv('POSTGRES_HOST', 'localhost')} "
            f"port={os.getenv('POSTGRES_PORT', '5432')} "
            f"dbname={os.getenv('POSTGRES_DB', 'genai')} "
            f"user={os.getenv('POSTGRES_USER', 'genai')} "
            f"password={os.getenv('POSTGRES_PASSWORD', 'genai')}"
        )

    def _connect(self):
        if self._conn is None:
            import psycopg  # lazy
            self._conn = psycopg.connect(self._dsn, autocommit=True)
        return self._conn

    def _ensure_schema(self, dim: int) -> None:
        if self._dim is not None:
            return
        self._dim = dim
        with self._connect().cursor() as cur:
            cur.execute(SCHEMA.format(dim=dim))

    # ---- indexing -------------------------------------------------------
    def add(self, chunks: list[Chunk]) -> None:
        if not chunks:
            return
        vectors = self._provider.embed([c.text for c in chunks])
        self._ensure_schema(len(vectors[0]))
        with self._connect().cursor() as cur:
            for c, v in zip(chunks, vectors):
                cur.execute(
                    """
                    INSERT INTO chunks (doc_id, chunk_id, text, metadata, embedding)
                    VALUES (%s, %s, %s, %s::jsonb, %s::vector)
                    ON CONFLICT (chunk_id) DO UPDATE
                    SET text = EXCLUDED.text,
                        metadata = EXCLUDED.metadata,
                        embedding = EXCLUDED.embedding
                    """,
                    (c.doc_id, c.chunk_id, c.text, json.dumps(c.metadata), _vec_literal(v)),
                )

    # ---- retrieval ------------------------------------------------------
    def search(
        self,
        query: str,
        k: int = 5,
        rrf_k: int = 60,
        rerank: bool = False,
        division: str | None = None,
    ) -> list[Hit]:
        qv = _vec_literal(self._provider.embed([query])[0])
        div_clause = "AND (metadata->>'division') = %(div)s" if division else ""
        params = {"q": query, "qv": qv, "n": max(k * 3, k), "div": division}

        lexical = self._rows(
            f"""
            SELECT chunk_id, doc_id, text, metadata,
                   ts_rank(tsv, plainto_tsquery('english', %(q)s)) AS s
            FROM chunks
            WHERE tsv @@ plainto_tsquery('english', %(q)s) {div_clause}
            ORDER BY s DESC LIMIT %(n)s
            """,
            params,
        )
        dense = self._rows(
            f"""
            SELECT chunk_id, doc_id, text, metadata,
                   1 - (embedding <=> %(qv)s::vector) AS s
            FROM chunks
            WHERE TRUE {div_clause}
            ORDER BY embedding <=> %(qv)s::vector LIMIT %(n)s
            """,
            params,
        )

        lex_rank = {r["chunk_id"]: i for i, r in enumerate(lexical)}
        den_rank = {r["chunk_id"]: i for i, r in enumerate(dense)}
        by_id = {r["chunk_id"]: r for r in (*dense, *lexical)}

        fused: dict[str, float] = {}
        for cid in by_id:
            score = 0.0
            if cid in lex_rank:
                score += 1 / (rrf_k + lex_rank[cid])
            if cid in den_rank:
                score += 1 / (rrf_k + den_rank[cid])
            fused[cid] = score

        ranked = sorted(fused.items(), key=lambda x: x[1], reverse=True)[:k]
        hits = []
        for cid, score in ranked:
            r = by_id[cid]
            chunk = Chunk(r["doc_id"], cid, r["text"], r["metadata"] or {})
            hits.append(Hit(chunk, round(score, 6), lex_rank.get(cid), den_rank.get(cid)))

        if rerank:
            q_terms = set(query.lower().split())
            for h in hits:
                overlap = len(q_terms & set(h.chunk.text.lower().split()))
                h.score = round(h.score + 0.001 * overlap, 6)
            hits.sort(key=lambda h: h.score, reverse=True)
        return hits

    def _rows(self, sql: str, params: dict) -> list[dict]:
        with self._connect().cursor() as cur:
            cur.execute(sql, params)
            cols = [d.name for d in cur.description]
            return [dict(zip(cols, row)) for row in cur.fetchall()]

    def count(self) -> int:
        try:
            return self._rows("SELECT COUNT(*) AS n FROM chunks", {})[0]["n"]
        except Exception:
            return 0

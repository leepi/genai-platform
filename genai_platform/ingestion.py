"""Ingestion pipeline: the data-processing lane that production RAG
architectures draw as discover -> parse -> chunk -> index -> report -> cleanup.

Here it runs in-process over local documents and is fully traced. In a real
deployment each stage becomes an orchestrated task (for example an Airflow DAG):
discover from a source (arXiv, S3, a CMS), parse with a document converter,
chunk, embed, and upsert into a vector + lexical store (pgvector / OpenSearch),
then emit a run report and clean up. Keeping the stages as plain, ordered,
observable steps makes the pipeline portable and debuggable; the orchestrator is
an implementation detail layered on top.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from pathlib import Path

from .observability import Tracer
from .retrieval import Chunk, HybridStore, chunk_document


@dataclass
class StageStat:
    stage: str
    count: int
    duration_ms: float


@dataclass
class IngestionManifest:
    run_id: str
    source: str
    discovered: int = 0
    parsed: int = 0
    chunks_indexed: int = 0
    skipped: int = 0
    stages: list[StageStat] = field(default_factory=list)

    def report(self) -> str:
        lines = [
            f"ingestion run {self.run_id} from {self.source}",
            f"  discovered : {self.discovered}",
            f"  parsed     : {self.parsed}",
            f"  skipped    : {self.skipped}",
            f"  indexed    : {self.chunks_indexed} chunks",
            "  stages:",
        ]
        for s in self.stages:
            lines.append(f"    {s.stage:<10} count={s.count:<4} {s.duration_ms:.1f}ms")
        return "\n".join(lines)

    def to_dict(self) -> dict:
        return {
            "run_id": self.run_id,
            "source": self.source,
            "discovered": self.discovered,
            "parsed": self.parsed,
            "chunks_indexed": self.chunks_indexed,
            "skipped": self.skipped,
            "stages": [{"stage": s.stage, "count": s.count, "duration_ms": s.duration_ms} for s in self.stages],
        }


def _run_id(source: str) -> str:
    return hashlib.md5(source.encode()).hexdigest()[:10]


def load_documents(source_dir: str | Path) -> list[dict]:
    """Discover and load .txt / .md documents from a directory. Stands in for a
    source connector + document parser (arXiv + Docling in the reference)."""
    base = Path(source_dir)
    docs: list[dict] = []
    for path in sorted(base.rglob("*")):
        if path.suffix.lower() in {".txt", ".md"} and path.is_file():
            docs.append({"doc_id": path.stem, "text": path.read_text(encoding="utf-8")})
    return docs


def ingest(
    store: HybridStore,
    documents: list[dict],
    source: str = "inline",
    target_tokens: int = 120,
    tracer: Tracer | None = None,
) -> IngestionManifest:
    """Run the pipeline stages against a store, recording a manifest. Idempotent
    on doc_id within a run: duplicate ids are skipped rather than double-indexed.
    """
    tracer = tracer or Tracer(tenant="ingestion")
    manifest = IngestionManifest(run_id=_run_id(source), source=source)
    seen: set[str] = set()
    valid: list[dict] = []

    with tracer.span("ingest.pipeline", source=source):
        with tracer.span("discover") as sp:
            manifest.discovered = len(documents)
            manifest.stages.append(StageStat("discover", len(documents), sp.duration_ms))

        with tracer.span("parse") as sp:
            for d in documents:
                text = (d.get("text") or "").strip()
                doc_id = d.get("doc_id") or ""
                if not text or not doc_id or doc_id in seen:
                    manifest.skipped += 1
                    continue
                seen.add(doc_id)
                valid.append({"doc_id": doc_id, "text": text, "metadata": d.get("metadata") or {}})
            manifest.parsed = len(valid)
            manifest.stages.append(StageStat("parse", len(valid), sp.duration_ms))

        all_chunks: list[Chunk] = []
        with tracer.span("chunk") as sp:
            for d in valid:
                all_chunks.extend(
                    chunk_document(d["doc_id"], d["text"], target_tokens=target_tokens, metadata=d["metadata"])
                )
            manifest.stages.append(StageStat("chunk", len(all_chunks), sp.duration_ms))

        with tracer.span("index") as sp:
            store.add(all_chunks)
            manifest.chunks_indexed = len(all_chunks)
            manifest.stages.append(StageStat("index", len(all_chunks), sp.duration_ms))

        with tracer.span("report") as sp:
            manifest.stages.append(StageStat("report", 1, sp.duration_ms))

        with tracer.span("cleanup") as sp:
            manifest.stages.append(StageStat("cleanup", 0, sp.duration_ms))

    return manifest

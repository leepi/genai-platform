"""Run the ingestion pipeline over a small document set, print the run manifest
(the 'daily report' of the pipeline), then query the freshly indexed store to
prove the lane is real and connected to retrieval.

    python -m examples.run_ingestion
"""
from genai_platform.config import get_embed_provider
from genai_platform.ingestion import ingest
from genai_platform.observability import Tracer
from genai_platform.retrieval import HybridStore

DOCS = [
    {"doc_id": "rrf", "text": "Reciprocal Rank Fusion merges multiple ranked lists into one without needing comparable score scales. It is a simple, robust way to combine lexical and dense retrieval."},
    {"doc_id": "chunking", "text": "Chunk size is a key RAG knob. Chunks that are too large dilute relevance; too small fragment meaning. Sentence-aware splitting with small overlap preserves local context."},
    {"doc_id": "hybrid", "text": "Hybrid retrieval combines BM25 keyword matching with dense vector similarity, so exact identifiers and paraphrases are both covered."},
    {"doc_id": "empty", "text": "   "},  # will be skipped at the parse stage
    {"doc_id": "rrf", "text": "duplicate id, will be skipped"},  # duplicate, skipped
]


def main() -> None:
    store = HybridStore(get_embed_provider())
    tracer = Tracer(tenant="ingestion")

    manifest = ingest(store, DOCS, source="example-docs", tracer=tracer)
    print(manifest.report())
    print()
    print(f"trace: latency={tracer.trace.total_latency_ms}ms spans={len(tracer.trace.spans)}")
    print()

    hits = store.search("how to combine keyword and semantic search", k=3, rerank=True)
    print("query against freshly indexed store:")
    for h in hits:
        print(f"  {h.chunk.doc_id}  score={h.score}")


if __name__ == "__main__":
    main()

"""Ingest the division knowledge bases into the configured store.

With the defaults this targets the in-memory store (a demonstration run). Set
GENAI_STORE=pgvector plus Postgres connection env (see .env.example) to populate
a real pgvector-backed store:

    GENAI_STORE=pgvector python -m examples.ingest_to_store
"""
from genai_platform.config import get_store, store_backend
from genai_platform.ingestion import ingest

from api.main import KNOWLEDGE_BASE


def main() -> None:
    store = get_store()
    print(f"store backend: {store_backend()}")
    for div, docs in KNOWLEDGE_BASE.items():
        tagged = [
            {"doc_id": f"{div}:{d['doc_id']}", "text": d["text"], "metadata": {"division": div}}
            for d in docs
        ]
        manifest = ingest(store, tagged, source=f"kb:{div}")
        print(manifest.report())
        print()


if __name__ == "__main__":
    main()

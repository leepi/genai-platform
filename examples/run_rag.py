"""Hybrid retrieval demo: index a corpus, run a query, show lexical vs dense
ranks and the fused result.

    python -m examples.run_rag
"""
from genai_platform.config import get_embed_provider
from genai_platform.retrieval import HybridStore, chunk_document

DOCS = {
    "d1": "BM25 is a lexical ranking function strong on exact terms and acronyms like HNSW.",
    "d2": "Dense vector retrieval captures semantic similarity and paraphrase between texts.",
    "d3": "Reciprocal Rank Fusion merges multiple ranked lists without comparable scores.",
    "d4": "Cross-encoder rerankers improve precision at the top of the result list.",
}


def main() -> None:
    store = HybridStore(get_embed_provider())
    for doc_id, text in DOCS.items():
        store.add(chunk_document(doc_id, text, target_tokens=60))

    query = "how to merge ranked lists from keyword and semantic search"
    print(f"QUERY: {query}\n")
    for h in store.search(query, k=4, rerank=True):
        print(f"{h.chunk.doc_id}  fused={h.score}  lex_rank={h.lexical_rank}  "
              f"dense_rank={h.dense_rank}")
        print(f"    {h.chunk.text}")


if __name__ == "__main__":
    main()

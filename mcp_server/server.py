"""A minimal MCP server exposing platform capabilities as tools over stdio.

Requires the optional 'mcp' dependency:  pip install "mcp[cli]"
Run it standalone:                        python -m mcp_server.server
Or wire it into an MCP client (Claude Desktop, an IDE, your own agent) by
pointing the client at this command.

It exposes two tools: a safe calculator and a document search backed by the
platform's hybrid retriever. This is the same retrieval code the in-process
agent uses - the MCP server is just another transport in front of it.
"""
from __future__ import annotations

from genai_platform.agent.tools import calculator
from genai_platform.config import get_embed_provider
from genai_platform.retrieval import HybridStore, chunk_document

_CORPUS = {
    "mcp": "The Model Context Protocol is an open standard for connecting AI "
           "applications to tools and data sources over a uniform interface.",
    "hybrid": "Hybrid retrieval fuses BM25 and dense vector search with "
              "Reciprocal Rank Fusion for better recall.",
}


def _build_store() -> HybridStore:
    store = HybridStore(get_embed_provider())
    for doc_id, text in _CORPUS.items():
        store.add(chunk_document(doc_id, text, target_tokens=80))
    return store


def main() -> None:
    try:
        from mcp.server.fastmcp import FastMCP
    except ImportError:
        raise SystemExit(
            "The 'mcp' package is not installed. Run: pip install \"mcp[cli]\""
        )

    mcp = FastMCP("genai-platform")
    store = _build_store()

    @mcp.tool()
    def calc(expression: str) -> str:
        """Evaluate an arithmetic expression safely."""
        return calculator(expression)

    @mcp.tool()
    def search_docs(query: str) -> str:
        """Search the platform knowledge base and return the top passages."""
        hits = store.search(query, k=3, rerank=True)
        return "\n".join(f"- {h.chunk.text}" for h in hits) or "No results."

    mcp.run()


if __name__ == "__main__":
    main()

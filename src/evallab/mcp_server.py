from __future__ import annotations

from typing import Any

try:
    from mcp.server.fastmcp import FastMCP
except ModuleNotFoundError:  # mcp 2.x renamed FastMCP to MCPServer
    from mcp.server.mcpserver import MCPServer as FastMCP

from .llm import LLMClient, get_client
from .rag import LegalIndex, answer_question, find_law, impact_analysis, load_laws

mcp = FastMCP("evallab-legal")

_index: LegalIndex | None = None
_client: LLMClient | None = None
_laws: dict[str, Any] | None = None


def _ensure() -> tuple[LegalIndex, LLMClient, dict[str, Any]]:
    global _index, _client, _laws
    if _index is None:
        _laws = load_laws()
        _index = LegalIndex(_laws)
    if _client is None:
        _client = get_client()
    assert _laws is not None
    return _index, _client, _laws


@mcp.tool()
def search_legal(query: str, law_id: str | None = None, limit: int = 5) -> dict[str, Any]:
    """法務サンプル条文をハイブリッド検索する。query: 検索語, law_id: 任意の法令ID, limit: 1..10."""
    index, _, _ = _ensure()
    hits = index.search(query, law_id=law_id, mode="hybrid", limit=max(1, min(int(limit), 10)))
    return {
        "query": query,
        "count": len(hits),
        "hits": [
            {
                "doc_id": h["doc_id"],
                "law_title": h["law_title"],
                "label": h["label"],
                "title": h["title"],
                "text": h["text"],
                "score": h["score"],
            }
            for h in hits
        ],
    }


@mcp.tool()
def ask_legal(question: str, law_id: str | None = None) -> dict[str, Any]:
    """法務サンプル条文に根拠付きで質問回答する（citation 付き JSON）。"""
    index, client, _ = _ensure()
    return answer_question(index, client, question, law_id=law_id, top_k=5, mode="hybrid")


@mcp.tool()
def impact_legal(law_id: str, old_version: str, new_version: str) -> dict[str, Any]:
    """法令の旧版と新版を比較し、改正影響のある参照条文とチェックリストを返す。"""
    _, _, laws = _ensure()
    law = find_law(laws, law_id)
    return impact_analysis(law, old_version, new_version)


if __name__ == "__main__":
    mcp.run()

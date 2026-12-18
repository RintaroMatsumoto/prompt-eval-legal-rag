from __future__ import annotations

from typing import Any

from ..llm import LLMClient, Message
from ..utils import extract_json
from .index import LegalIndex


def format_contexts(hits: list[dict[str, Any]]) -> str:
    lines = []
    for h in hits:
        lines.append(f"[{h['doc_id']}] {h['law_title']} {h['label']}（{h['title']}）: {h['text']}")
    return "\n".join(lines)


def build_rag_messages(question: str, hits: list[dict[str, Any]]) -> list[Message]:
    system = (
        "あなたは法務アシスタントです。提示された条文のみに基づいて質問に回答し、"
        "必ずJSONで {\"answer\": \"...\", \"citations\": [\"doc_id\"]} を返してください。"
        "根拠がない場合は answer に「分かりません」と書き、citations は空配列にしてください。"
        "citations には参照条文の doc_id をそのまま入れてください。"
    )
    user = (
        f"# 質問\n{question}\n\n"
        f"# 参照条文\n{format_contexts(hits)}\n"
    )
    return [Message("system", system), Message("user", user)]


def answer_question(
    index: LegalIndex,
    client: LLMClient,
    question: str,
    *,
    law_id: str | None = None,
    top_k: int = 5,
    mode: str = "hybrid",
) -> dict[str, Any]:
    hits = index.search(question, law_id=law_id, mode=mode, limit=top_k)
    retrieved = [
        {
            "doc_id": h["doc_id"],
            "law_title": h["law_title"],
            "label": h["label"],
            "title": h["title"],
            "score": h["score"],
        }
        for h in hits
    ]
    if not hits:
        return {
            "answer": "分かりません",
            "citations": [],
            "citation_valid": True,
            "retrieved": [],
            "candidate_doc_ids": [],
        }
    raw = client.generate(build_rag_messages(question, hits), temperature=0.0)
    try:
        data = extract_json(raw)
    except ValueError as exc:
        raise ValueError(f"LLM returned non-JSON for legal answer: {raw[:160]!r}") from exc
    if not isinstance(data, dict):
        raise ValueError(f"LLM JSON is not an object: {data!r}")
    answer = str(data.get("answer", "")).strip()
    raw_cits = data.get("citations", [])
    citations: list[str] = []
    if isinstance(raw_cits, list):
        for c in raw_cits:
            if isinstance(c, str) and c not in citations:
                citations.append(c)
    retrieved_ids = [h["doc_id"] for h in hits]
    citations_exist = all(c in retrieved_ids for c in citations)
    non_empty_ok = bool(citations) or ("分かりません" in answer)
    citation_valid = bool(citations_exist and non_empty_ok)
    return {
        "answer": answer,
        "citations": citations,
        "citation_valid": citation_valid,
        "retrieved": retrieved,
        "candidate_doc_ids": retrieved_ids,
    }

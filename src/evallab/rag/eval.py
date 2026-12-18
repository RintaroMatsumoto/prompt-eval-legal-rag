from __future__ import annotations

import math
from typing import Any, Sequence

from ..llm import LLMClient
from .generate import answer_question
from .index import LegalIndex


def recall_at_k(retrieved_ids: Sequence[str], expected_ids: Sequence[str], k: int) -> float:
    exp = set(expected_ids)
    if not exp:
        return 0.0
    top = set(retrieved_ids[:k])
    return len(exp & top) / len(exp)


def mrr(retrieved_ids: Sequence[str], expected_ids: Sequence[str]) -> float:
    exp = set(expected_ids)
    for i, doc_id in enumerate(retrieved_ids, start=1):
        if doc_id in exp:
            return 1.0 / i
    return 0.0


def ndcg_at_k(retrieved_ids: Sequence[str], expected_ids: Sequence[str], k: int) -> float:
    exp = set(expected_ids)
    if not exp:
        return 0.0
    dcg = 0.0
    for i, doc_id in enumerate(retrieved_ids[:k]):
        if doc_id in exp:
            dcg += 1.0 / math.log2(i + 2)
    idcg = sum(1.0 / math.log2(i + 2) for i in range(min(len(exp), k)))
    return dcg / idcg if idcg > 0 else 0.0


def evaluate_retrieval(
    index: LegalIndex,
    queries: list[dict[str, Any]],
    *,
    mode: str = "hybrid",
    k: int = 5,
) -> dict[str, Any]:
    per_query: list[dict[str, Any]] = []
    for q in queries:
        hits = index.search(q["question"], law_id=q.get("law_id"), mode=mode, limit=k)
        ids = [h["doc_id"] for h in hits]
        expected = list(q.get("expected_doc_ids", []))
        per_query.append(
            {
                "id": q["id"],
                "retrieved": ids,
                "expected": expected,
                "recall@k": recall_at_k(ids, expected, k),
                "mrr": mrr(ids, expected),
                "ndcg@k": ndcg_at_k(ids, expected, k),
                "zero_hit": len(ids) == 0,
            }
        )
    n = len(per_query) or 1
    return {
        "mode": mode,
        "k": k,
        "n": len(per_query),
        "recall@k": sum(p["recall@k"] for p in per_query) / n,
        "mrr": sum(p["mrr"] for p in per_query) / n,
        "ndcg@k": sum(p["ndcg@k"] for p in per_query) / n,
        "zero_hit_rate": sum(1 for p in per_query if p["zero_hit"]) / n,
        "per_query": per_query,
    }


def evaluate_answers(
    index: LegalIndex,
    client: LLMClient,
    queries: list[dict[str, Any]],
    *,
    top_k: int = 5,
    mode: str = "hybrid",
) -> dict[str, Any]:
    per_query: list[dict[str, Any]] = []
    for q in queries:
        res = answer_question(index, client, q["question"], law_id=q.get("law_id"), top_k=top_k, mode=mode)
        expected = set(q.get("expected_doc_ids", []))
        cited = set(res["citations"])
        per_query.append(
            {
                "id": q["id"],
                "citations": res["citations"],
                "expected": sorted(expected),
                "citation_valid": res["citation_valid"],
                "expected_cited": bool(expected & cited),
                "retrieval_recall@k": recall_at_k([h["doc_id"] for h in res["retrieved"]], list(expected), top_k),
            }
        )
    n = len(per_query) or 1
    return {
        "provider": getattr(client, "name", "unknown"),
        "mode": mode,
        "top_k": top_k,
        "n": len(per_query),
        "citation_valid_rate": sum(1 for p in per_query if p["citation_valid"]) / n,
        "expected_citation_hit_rate": sum(1 for p in per_query if p["expected_cited"]) / n,
        "retrieval_recall@k": sum(p["retrieval_recall@k"] for p in per_query) / n,
        "per_query": per_query,
    }

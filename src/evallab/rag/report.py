from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from ..llm import LLMClient
from .eval import evaluate_answers, evaluate_retrieval
from .index import LegalIndex


def run_legal_eval(
    index: LegalIndex,
    queries: list[dict[str, Any]],
    client: LLMClient,
    *,
    k: int = 5,
    modes: tuple[str, ...] = ("bm25", "vector", "hybrid"),
) -> dict[str, Any]:
    retrieval = {mode: evaluate_retrieval(index, queries, mode=mode, k=k) for mode in modes}
    answers = evaluate_answers(index, client, queries, top_k=k, mode="hybrid")
    return {
        "provider": getattr(client, "name", "unknown"),
        "model": getattr(client, "model", ""),
        "n_queries": len(queries),
        "k": k,
        "retrieval": retrieval,
        "answers": answers,
    }


def render_markdown_report(result: dict[str, Any]) -> str:
    provider = result.get("provider")
    model = result.get("model") or ""
    k = result.get("k", 5)
    lines = [
        "# Legal RAG Evaluation Report",
        "",
        f"- provider: `{provider}` {f'(`{model}`)' if model else ''}",
        f"- queries: {result.get('n_queries')} / k: {k}",
        "",
    ]
    if provider == "mock":
        lines += [
            "> NOTE: provider=mock の回答指標はパイプライン動作確認用です。検索指標（bm25/vector/hybrid）は索引のみで決まるため実測値として扱えます。",
            "",
        ]
    lines += [
        "## Retrieval",
        "",
        f"| mode | Recall@{k} | MRR | nDCG@{k} | zero-hit rate |",
        "|---|---:|---:|---:|---:|",
    ]
    for mode, r in result.get("retrieval", {}).items():
        lines.append(
            f"| {mode} | {r['recall@k']:.3f} | {r['mrr']:.3f} | {r['ndcg@k']:.3f} | {r['zero_hit_rate']:.3f} |"
        )
    ans = result.get("answers", {})
    lines += [
        "",
        "## Answer evaluation (hybrid retrieval)",
        "",
        f"- citation valid rate: {ans.get('citation_valid_rate', 0):.3f}",
        f"- expected citation hit rate: {ans.get('expected_citation_hit_rate', 0):.3f}",
        f"- retrieval Recall@{k}: {ans.get('retrieval_recall@k', 0):.3f}",
        "",
        "| id | citation_valid | expected_cited | citations |",
        "|---|---|---|---|",
    ]
    for p in ans.get("per_query", []):
        lines.append(
            f"| {p['id']} | {p['citation_valid']} | {p['expected_cited']} | {', '.join(p['citations']) or '-'} |"
        )
    lines.append("")
    return "\n".join(lines)


def save_report(result: dict[str, Any], out_dir: str | Path) -> tuple[Path, Path]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    json_path = out / "legal_eval_report.json"
    md_path = out / "legal_eval_report.md"
    json_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    md_path.write_text(render_markdown_report(result), encoding="utf-8")
    return json_path, md_path

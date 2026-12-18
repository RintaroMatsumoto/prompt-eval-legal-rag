from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Sequence

from ..judge import DEFAULT_CRITERIA, bootstrap_ci, format_reference, mean, pairwise_judge, pointwise_judge
from ..llm import LLMClient
from .variants import PromptVariant, default_variants


def _aggregate(items: list[dict], criteria: Sequence[str]) -> dict[str, Any]:
    overall = [it["overall"] for it in items]
    ci = bootstrap_ci(overall, seed=0) if overall else (0.0, 0.0)
    per_criterion = {c: round(mean([it["scores"][c] for it in items]), 4) for c in criteria}
    return {
        "n": len(items),
        "overall_mean": round(mean(overall), 4) if overall else 0.0,
        "overall_ci95": [round(ci[0], 4), round(ci[1], 4)],
        "per_criterion": per_criterion,
    }


def run_prompt_eval(
    client: LLMClient,
    tasks: list[dict],
    variants: Sequence[PromptVariant] | None = None,
    criteria: Sequence[str] = DEFAULT_CRITERIA,
    pairwise_limit: int = 6,
) -> dict[str, Any]:
    variants = list(variants or default_variants())
    responses: dict[tuple[str, str], str] = {}
    variants_out: dict[str, Any] = {}

    for variant in variants:
        items: list[dict] = []
        for task in tasks:
            messages = variant.build_messages(task["input"])
            response = client.generate(messages, temperature=0.0)
            responses[(variant.id, task["id"])] = response
            reference = format_reference(task["expected"])
            scores = pointwise_judge(client, task["input"], response, reference, criteria)
            items.append(
                {
                    "id": task["id"],
                    "scores": scores,
                    "overall": mean(list(scores.values())),
                    "response_chars": len(response),
                    "response_preview": response[:200],
                }
            )
        agg = _aggregate(items, criteria)
        agg["description"] = variant.description
        agg["name"] = variant.name
        agg["items"] = items
        variants_out[variant.id] = agg

    result: dict[str, Any] = {
        "provider": getattr(client, "name", "unknown"),
        "model": getattr(client, "model", ""),
        "n_tasks": len(tasks),
        "criteria": list(criteria),
        "variants": variants_out,
    }

    # Pairwise comparison between baseline (first) and improved (last), with position swap.
    base = variants[0]
    improved = variants[-1]
    n_pair = max(0, min(pairwise_limit, len(tasks)))
    details: list[dict[str, Any]] = []
    improved_wins = 0
    consistent = 0
    for task in tasks[:n_pair]:
        resp_base = responses[(base.id, task["id"])]
        resp_imp = responses[(improved.id, task["id"])]
        reference = format_reference(task["expected"])
        # Order 1: A=improved, B=base
        r1 = pairwise_judge(client, task["input"], resp_imp, resp_base, reference)
        w1 = {"A": improved.id, "B": base.id, "tie": "tie"}[r1["winner"]]
        # Order 2: A=base, B=improved
        r2 = pairwise_judge(client, task["input"], resp_base, resp_imp, reference)
        w2 = {"A": base.id, "B": improved.id, "tie": "tie"}[r2["winner"]]
        is_consistent = w1 == w2
        consistent += int(is_consistent)
        improved_wins += int(w1 == improved.id)
        details.append(
            {
                "id": task["id"],
                "order_improved_first": w1,
                "order_base_first": w2,
                "consistent": is_consistent,
            }
        )
    result["pairwise"] = {
        "baseline": base.id,
        "improved": improved.id,
        "n": n_pair,
        "improved_win_rate": round(improved_wins / n_pair, 4) if n_pair else 0.0,
        "position_consistency": round(consistent / n_pair, 4) if n_pair else 0.0,
        "details": details,
    }
    return result


def render_markdown_report(result: dict[str, Any]) -> str:
    provider = result.get("provider")
    model = result.get("model") or ""
    lines = [
        "# Prompt Evaluation Report",
        "",
        f"- provider: `{provider}` {f'(`{model}`)' if model else ''}",
        f"- tasks: {result.get('n_tasks')}",
        f"- criteria: {', '.join(result.get('criteria', []))}",
        "",
    ]
    if provider == "mock":
        lines += [
            "> NOTE: provider=mock の数値はパイプライン動作確認用のダミーです。実測値としては使わず、Ollama など実モデルで再実行してください。",
            "",
        ]
    lines += [
        "## Variant summary",
        "",
        "| variant | overall mean | 95% CI | " + " | ".join(result.get("criteria", [])) + " |",
        "|---|---:|---:|" + "---:|" * len(result.get("criteria", [])),
    ]
    for vid, data in result["variants"].items():
        crit_cells = " | ".join(f"{data['per_criterion'][c]:.2f}" for c in result["criteria"])
        ci = data["overall_ci95"]
        lines.append(
            f"| {vid} | {data['overall_mean']:.2f} | [{ci[0]:.2f}, {ci[1]:.2f}] | {crit_cells} |"
        )
    pw = result.get("pairwise", {})
    lines += [
        "",
        "## Pairwise (position swapped)",
        "",
        f"- baseline: `{pw.get('baseline')}` / improved: `{pw.get('improved')}`",
        f"- n: {pw.get('n')} / improved win rate: {pw.get('improved_win_rate')} / position consistency: {pw.get('position_consistency')}",
        "",
        "| id | order1 (improved first) | order2 (base first) | consistent |",
        "|---|---|---|---|",
    ]
    for d in pw.get("details", []):
        lines.append(f"| {d['id']} | {d['order_improved_first']} | {d['order_base_first']} | {d['consistent']} |")
    lines.append("")
    return "\n".join(lines)


def save_report(result: dict[str, Any], out_dir: str | Path) -> tuple[Path, Path]:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    json_path = out / "prompt_eval_report.json"
    md_path = out / "prompt_eval_report.md"
    json_path.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    md_path.write_text(render_markdown_report(result), encoding="utf-8")
    return json_path, md_path

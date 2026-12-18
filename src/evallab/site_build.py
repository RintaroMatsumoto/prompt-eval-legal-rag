from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .config import REPORTS_DIR, ROOT_DIR


def _condense_prompt(data: dict[str, Any] | None) -> dict[str, Any] | None:
    if not data:
        return None
    variants = {}
    for vid, v in data.get("variants", {}).items():
        variants[vid] = {
            "name": v.get("name", vid),
            "description": v.get("description", ""),
            "overall_mean": v.get("overall_mean"),
            "overall_ci95": v.get("overall_ci95"),
            "per_criterion": v.get("per_criterion", {}),
        }
    pw = data.get("pairwise", {})
    return {
        "provider": data.get("provider"),
        "model": data.get("model") or "",
        "n_tasks": data.get("n_tasks"),
        "criteria": data.get("criteria", []),
        "variants": variants,
        "pairwise": {
            "baseline": pw.get("baseline"),
            "improved": pw.get("improved"),
            "n": pw.get("n"),
            "improved_win_rate": pw.get("improved_win_rate"),
            "position_consistency": pw.get("position_consistency"),
        },
    }


def _condense_legal(data: dict[str, Any] | None) -> dict[str, Any] | None:
    if not data:
        return None
    retrieval = {
        mode: {
            "recall@k": r.get("recall@k"),
            "mrr": r.get("mrr"),
            "ndcg@k": r.get("ndcg@k"),
            "zero_hit_rate": r.get("zero_hit_rate"),
        }
        for mode, r in data.get("retrieval", {}).items()
    }
    ans = data.get("answers", {})
    return {
        "provider": data.get("provider"),
        "model": data.get("model") or "",
        "n_queries": data.get("n_queries"),
        "k": data.get("k"),
        "retrieval": retrieval,
        "answers": {
            "citation_valid_rate": ans.get("citation_valid_rate"),
            "expected_citation_hit_rate": ans.get("expected_citation_hit_rate"),
            "retrieval_recall@k": ans.get("retrieval_recall@k"),
        },
    }


def build_site(site_dir: str | Path | None = None, reports_dir: str | Path | None = None) -> Path:
    site = Path(site_dir) if site_dir else ROOT_DIR / "site"
    reports = Path(reports_dir) if reports_dir else REPORTS_DIR
    data_dir = site / "data"
    data_dir.mkdir(parents=True, exist_ok=True)

    prompt_path = reports / "prompt_eval" / "prompt_eval_report.json"
    legal_path = reports / "legal_eval" / "legal_eval_report.json"
    prompt = json.loads(prompt_path.read_text(encoding="utf-8")) if prompt_path.is_file() else None
    legal = json.loads(legal_path.read_text(encoding="utf-8")) if legal_path.is_file() else None

    payload = {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "prompt_eval": _condense_prompt(prompt),
        "legal_eval": _condense_legal(legal),
        "notes": [
            "法務コーパスは評価用に作成した架空のサンプル条文（synthetic）です。",
            "provider=mock の数値はオフライン動作確認用です。実測は Ollama など実モデルで再実行してください。",
        ],
    }
    out = data_dir / "results.json"
    out.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return out

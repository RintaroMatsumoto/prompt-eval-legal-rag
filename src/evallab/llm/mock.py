from __future__ import annotations

import json
import re
from typing import Any

from .base import Message

DEFAULT_CRITERIA = ["正確な分類", "緊急度の適切さ", "要約の的確さ", "返信の実用性", "形式遵守"]
_REQUIRED_FIELDS = {"category", "urgency", "summary", "reply"}


class MockLLM:
    """Deterministic offline stand-in used for CI and smoke demos.

    It never calls a network service. Its answers are intentionally simple
    heuristics so the whole pipeline (prompt variants -> judge -> report)
    can be exercised without a GPU. Real measurements should use OllamaClient.
    """

    name = "mock"

    def __init__(self, model: str = "mock-deterministic") -> None:
        self.model = model

    def generate(
        self,
        messages: list[Message],
        *,
        temperature: float = 0.0,
        max_tokens: int | None = None,
    ) -> str:
        system = "\n".join(m.content for m in messages if m.role == "system")
        user = "\n".join(m.content for m in messages if m.role == "user")

        if "厳格な評価者" in system:
            if "# 回答A" in user and "# 回答B" in user:
                return self._pairwise(user)
            return self._pointwise(user)
        if "法務アシスタント" in system:
            return self._rag_answer(user)
        return self._candidate(system, user)

    # ------------------------------------------------------------------ candidate
    @staticmethod
    def _extract_input(user: str) -> str:
        blocks = re.findall(r"# 入力\s*\n(.*?)(?=\n# |\Z)", user, re.S)
        return (blocks[-1] if blocks else user).strip()

    @staticmethod
    def _classify(text: str) -> str:
        if any(k in text for k in ("解約",)):
            return "cancellation"
        if any(k in text for k in ("エラー", "つながら", "障害", "ログイン", "消えました", "API", "認証")):
            return "technical"
        if any(k in text for k in ("請求", "料金", "領収書", "プラン", "二重請求")):
            return "billing"
        return "other"

    @staticmethod
    def _urgency(text: str) -> str:
        if any(k in text for k in ("至急", "急いで", "止まって", "障害", "消えました")):
            return "high"
        return "normal"

    def _candidate(self, system: str, user: str) -> str:
        prompt = system + "\n" + user
        if "JSON" not in prompt:
            return "お問い合わせ内容を確認しました。担当者より改めてご連絡いたします。"
        text = self._extract_input(user)
        category = self._classify(text)
        urgency = self._urgency(text)
        summary = text if len(text) <= 32 else text[:32] + "…"
        reply = (
            f"ご連絡ありがとうございます。{summary}について確認のうえ、"
            "担当者よりあらためてご案内いたします。"
        )
        return json.dumps(
            {"category": category, "urgency": urgency, "summary": summary, "reply": reply},
            ensure_ascii=False,
        )

    # ------------------------------------------------------------------ judge
    @staticmethod
    def _try_json(text: str) -> tuple[dict[str, Any] | None, bool]:
        raw = (text or "").strip()
        try:
            obj = json.loads(raw)
        except Exception:
            return None, False
        if isinstance(obj, dict):
            return obj, True
        return None, False

    @staticmethod
    def _structural_score(response: str) -> int:
        obj, ok = MockLLM._try_json(response)
        if not ok:
            return 1
        score = 3
        if _REQUIRED_FIELDS <= set(obj.keys()):
            score += 2
        if all(str(obj.get(k, "")).strip() for k in ("category", "urgency", "summary", "reply")):
            score += 2
        return min(score, 5)

    def _pointwise(self, user: str) -> str:
        ref_block = ""
        m_ref = re.search(r"# 参考（正解）\n(.*?)\n# 評価対象の回答", user, re.S)
        if m_ref:
            ref_block = m_ref.group(1)
        exp_cat = (re.search(r"カテゴリ:\s*(\w+)", ref_block) or [None, ""])[1]
        exp_urg = (re.search(r"緊急度:\s*(\w+)", ref_block) or [None, ""])[1]

        criteria = DEFAULT_CRITERIA
        m_crit = re.search(r"# 評価基準\n(.*?)\n# ", user, re.S)
        if m_crit:
            found = re.findall(r"^- ([^:\n]+):", m_crit.group(1), re.M)
            if found:
                criteria = [x.strip() for x in found]

        response = user.split("# 評価対象の回答", 1)[1].strip() if "# 評価対象の回答" in user else ""
        obj, ok = self._try_json(response)
        cat_ok = bool(ok and obj is not None and obj.get("category") == exp_cat)
        urg_ok = bool(ok and obj is not None and obj.get("urgency") == exp_urg)
        summary_ok = bool(ok and obj is not None and str(obj.get("summary", "")).strip())
        reply_ok = bool(ok and obj is not None and len(str(obj.get("reply", "")).strip()) >= 10)
        format_ok = bool(ok and obj is not None and _REQUIRED_FIELDS <= set(obj.keys()))

        base_scores = {
            "正確な分類": 5 if cat_ok else (2 if ok else 1),
            "緊急度の適切さ": 5 if urg_ok else (2 if ok else 1),
            "要約の的確さ": 4 if summary_ok else (2 if ok else 1),
            "返信の実用性": 4 if reply_ok else (2 if ok else 1),
            "形式遵守": 5 if format_ok else (3 if ok else 1),
        }
        fallback = self._structural_score(response)
        scores = {c: base_scores.get(c, fallback) for c in criteria}
        return json.dumps(scores, ensure_ascii=False)

    def _pairwise(self, user: str) -> str:
        a_block = ""
        b_block = ""
        m_a = re.search(r"# 回答A\s*\n(.*?)\n# 回答B", user, re.S)
        m_b = re.search(r"# 回答B\s*\n(.*)", user, re.S)
        if m_a:
            a_block = m_a.group(1)
        if m_b:
            b_block = m_b.group(1)
        sa = self._structural_score(a_block)
        sb = self._structural_score(b_block)
        if sa > sb:
            winner = "A"
        elif sb > sa:
            winner = "B"
        else:
            winner = "tie"
        return json.dumps({"winner": winner, "reason": "mock heuristic structural comparison"}, ensure_ascii=False)

    # ------------------------------------------------------------------ legal RAG
    def _rag_answer(self, user: str) -> str:
        contexts = re.findall(r"^\[([^\]]+)\]\s*(.+)$", user, re.M)
        if not contexts:
            return json.dumps({"answer": "分かりません", "citations": []}, ensure_ascii=False)
        doc_id, line = contexts[0]
        text = line.split(":", 1)[-1].strip() if ":" in line else line.strip()
        snippet = text if len(text) <= 90 else text[:90] + "…"
        answer = f"提示された条文によると、{snippet}"
        return json.dumps({"answer": answer, "citations": [doc_id]}, ensure_ascii=False)

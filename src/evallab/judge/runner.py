from __future__ import annotations

from typing import Sequence

from ..llm import LLMClient, Message
from ..utils import extract_json

DEFAULT_CRITERIA = ["正確な分類", "緊急度の適切さ", "要約の的確さ", "返信の実用性", "形式遵守"]
ANCHORS = "1: 全く満たしていない / 2: あまり満たしていない / 3: 一部満たしている / 4: おおむね満たしている / 5: 完全に満たしている"


def format_reference(expected: dict) -> str:
    points = expected.get("reply_points") or []
    points_text = "、".join(points) if isinstance(points, list) else str(points)
    return (
        f"カテゴリ: {expected.get('category', '')}\n"
        f"緊急度: {expected.get('urgency', '')}\n"
        f"要約の要点: {expected.get('summary', '')}\n"
        f"返信の要点: {points_text}"
    )


def build_pointwise_messages(
    input_text: str,
    response: str,
    reference_text: str,
    criteria: Sequence[str] = DEFAULT_CRITERIA,
) -> list[Message]:
    crit_lines = "\n".join(f"- {c}: {ANCHORS}" for c in criteria)
    system = (
        "あなたは厳格な評価者です。以下の評価基準に従い、評価対象の回答を1〜5点で採点してください。"
        "出力はJSONのみとし、各基準名をキーにしたオブジェクトにしてください。"
        "例: {\"基準名\": 点数}"
    )
    user = (
        f"# 評価基準\n{crit_lines}\n\n"
        f"# 入力\n{input_text}\n\n"
        f"# 参考（正解）\n{reference_text}\n\n"
        f"# 評価対象の回答\n{response}\n"
    )
    return [Message("system", system), Message("user", user)]


def build_pairwise_messages(
    input_text: str,
    response_a: str,
    response_b: str,
    reference_text: str | None = None,
) -> list[Message]:
    system = (
        "あなたは厳格な評価者です。2つの回答AとBを比較し、どちらが優れているか選んでください。"
        "出力はJSONのみとし、{\"winner\": \"A\" または \"B\" または \"tie\", \"reason\": \"短い理由\"} の形式で返してください。"
    )
    ref = f"\n# 参考（正解）\n{reference_text}\n" if reference_text else ""
    user = (
        f"# 入力\n{input_text}\n{ref}\n"
        f"# 回答A\n{response_a}\n\n"
        f"# 回答B\n{response_b}\n"
    )
    return [Message("system", system), Message("user", user)]


def pointwise_judge(
    client: LLMClient,
    input_text: str,
    response: str,
    reference_text: str,
    criteria: Sequence[str] = DEFAULT_CRITERIA,
) -> dict[str, float]:
    messages = build_pointwise_messages(input_text, response, reference_text, criteria)
    raw = client.generate(messages, temperature=0.0)
    try:
        data = extract_json(raw)
    except ValueError as exc:
        raise ValueError(f"judge returned non-JSON: {raw[:120]!r}") from exc
    if not isinstance(data, dict):
        raise ValueError(f"judge JSON is not an object: {data!r}")
    scores: dict[str, float] = {}
    for c in criteria:
        if c not in data:
            raise ValueError(f"judge omitted criterion {c!r}")
        try:
            val = float(data[c])
        except Exception as exc:
            raise ValueError(f"judge score for {c!r} is not numeric: {data[c]!r}") from exc
        if not (1.0 <= val <= 5.0):
            raise ValueError(f"judge score for {c!r} out of range 1..5: {val}")
        scores[c] = val
    return scores


def pairwise_judge(
    client: LLMClient,
    input_text: str,
    response_a: str,
    response_b: str,
    reference_text: str | None = None,
) -> dict[str, str]:
    messages = build_pairwise_messages(input_text, response_a, response_b, reference_text)
    raw = client.generate(messages, temperature=0.0)
    try:
        data = extract_json(raw)
    except ValueError as exc:
        raise ValueError(f"pairwise judge returned non-JSON: {raw[:120]!r}") from exc
    if not isinstance(data, dict) or data.get("winner") not in ("A", "B", "tie"):
        raise ValueError(f"pairwise judge returned invalid result: {data!r}")
    return {"winner": str(data["winner"]), "reason": str(data.get("reason", ""))}

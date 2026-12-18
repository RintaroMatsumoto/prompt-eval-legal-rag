from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

from ..llm import Message


@dataclass(frozen=True)
class PromptVariant:
    id: str
    name: str
    description: str
    builder: Callable[[str], list[Message]]

    def build_messages(self, input_text: str) -> list[Message]:
        return self.builder(input_text)


def _v1_naive(input_text: str) -> list[Message]:
    system = "あなたは有能なAIアシスタントです。"
    user = f"次のお問い合わせに対応してください。\n\n{input_text}"
    return [Message("system", system), Message("user", user)]


def _v2_structured(input_text: str) -> list[Message]:
    system = "あなたは丁寧で正確なカスタマーサポート担当者です。指示された形式を守って回答してください。"
    user = (
        "次のお問い合わせを分類し、要約と返信案を作成してください。\n\n"
        f"# 入力\n{input_text}\n\n"
        "# 出力形式\n"
        "JSONのみで、次のキーを持つオブジェクトを返してください。\n"
        "- category: billing / cancellation / technical / other のいずれか\n"
        "- urgency: high または normal\n"
        "- summary: 問い合わせ内容の要約（40文字以内）\n"
        "- reply: お客様への返信案（丁寧な日本語）"
    )
    return [Message("system", system), Message("user", user)]


def _v3_fewshot(input_text: str) -> list[Message]:
    system = (
        "あなたはカスタマーサポートの分類・返信の専門家です。"
        "出力はJSONオブジェクトのみとし、コードフェンスや前置き・後書きを一切含めないでください。"
    )
    user = (
        "以下の定義と例に従い、問い合わせを処理してください。\n\n"
        "# カテゴリ定義\n"
        "- billing: 請求・料金・領収書・支払いに関する問い合わせ\n"
        "- cancellation: 解約・契約終了に関する問い合わせ\n"
        "- technical: 障害・エラー・ログイン・データ不具合に関する問い合わせ\n"
        "- other: 上記に当てはまらない問い合わせ\n\n"
        "# 緊急度の定義\n"
        "- high: サービス停止、業務への重大な支障、至急対応の明示がある\n"
        "- normal: 上記以外\n\n"
        "# 例1\n"
        "# 入力\n料金プランを変更したいです。\n"
        "# 出力\n"
        '{"category": "billing", "urgency": "normal", "summary": "料金プラン変更の希望", '
        '"reply": "ご連絡ありがとうございます。変更手続きのご案内をいたします。"}\n\n'
        "# 例2\n"
        "# 入力\n昨日からサービスにつながらず、業務が止まっています。\n"
        "# 出力\n"
        '{"category": "technical", "urgency": "high", "summary": "サービス障害による業務停止", '
        '"reply": "ご迷惑をおかけし申し訳ございません。至急状況を確認いたします。"}\n\n'
        f"# 入力\n{input_text}\n\n"
        "# 出力（JSONのみ）"
    )
    return [Message("system", system), Message("user", user)]


def default_variants() -> list[PromptVariant]:
    return [
        PromptVariant(
            id="v1_naive",
            name="v1: 素朴な依頼",
            description="役割・形式・例示なし。入力だけを渡すベースライン。",
            builder=_v1_naive,
        ),
        PromptVariant(
            id="v2_structured",
            name="v2: 構造化指示",
            description="役割、出力キー、カテゴリ/緊急度の値を明示。例示なし。",
            builder=_v2_structured,
        ),
        PromptVariant(
            id="v3_fewshot",
            name="v3: 定義＋Few-shot＋厳格な形式",
            description="カテゴリ/緊急度の定義、2例のFew-shot、JSONのみの厳格指示。",
            builder=_v3_fewshot,
        ),
    ]

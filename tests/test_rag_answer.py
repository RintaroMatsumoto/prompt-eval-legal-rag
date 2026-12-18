from evallab.llm import MockLLM
from evallab.rag import LegalIndex, answer_question, evaluate_answers, load_laws, load_queries


class StubLLM:
    name = "stub"
    model = "stub"

    def __init__(self, response: str) -> None:
        self.response = response

    def generate(self, messages, *, temperature=0.0, max_tokens=None) -> str:
        return self.response


def _index():
    return LegalIndex(load_laws())


def test_answer_with_mock_has_valid_citation():
    res = answer_question(_index(), MockLLM(), "委託先の確認頻度は？", law_id="LAW-INFO")
    assert res["citation_valid"] is True
    assert res["citations"]
    assert set(res["citations"]) <= set(res["candidate_doc_ids"])
    assert "分かりません" not in res["answer"]


def test_answer_no_hits_returns_unknown():
    res = answer_question(_index(), MockLLM(), "zzzzqqqqxxxx", law_id="LAW-INFO")
    assert res["citations"] == []
    assert "分かりません" in res["answer"]
    assert res["citation_valid"] is True


def test_invalid_citation_is_flagged():
    res = answer_question(
        _index(),
        StubLLM('{"answer": "根拠です", "citations": ["LAW-INFO:2026:A999"]}'),
        "委託先の確認頻度は？",
        law_id="LAW-INFO",
    )
    assert res["citation_valid"] is False


def test_answer_eval_runs():
    queries = load_queries()
    out = evaluate_answers(_index(), MockLLM(), queries, top_k=5, mode="hybrid")
    assert out["n"] == 16
    assert out["citation_valid_rate"] == 1.0
    assert out["retrieval_recall@k"] >= 0.8
    assert out["expected_citation_hit_rate"] > 0.0

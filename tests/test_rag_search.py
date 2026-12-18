import pytest

from evallab.rag import LegalIndex, evaluate_retrieval, load_laws, load_queries


@pytest.fixture(scope="module")
def index():
    return LegalIndex(load_laws())


def test_index_counts(index):
    # 29 documents across 2 versions of 3 synthetic laws
    assert index.count() == 29


def test_search_finds_relevant_latest_article(index):
    hits = index.search("委託先", law_id="LAW-INFO", mode="hybrid", limit=5)
    assert hits
    assert hits[0]["doc_id"] == "LAW-INFO:2026:A4"
    assert hits[0]["law_id"] == "LAW-INFO"
    assert hits[0]["version"] == "2026"


def test_modes_and_old_version_filtering(index):
    for mode in ("bm25", "vector", "hybrid"):
        hits = index.search("記録の保存期間", mode=mode, limit=3)
        assert hits, mode
    latest = index.search("委託先", law_id="LAW-INFO", mode="bm25", limit=10)
    assert all(h["version"] == "2026" for h in latest)
    with_old = index.search("委託先", law_id="LAW-INFO", mode="bm25", limit=10, include_old=True)
    assert any(h["version"] == "2024" for h in with_old)


def test_empty_query_returns_empty(index):
    assert index.search("   ") == []
    with pytest.raises(ValueError):
        index.search("x", mode="nope")


def test_retrieval_eval_runs_and_hybrid_is_competitive(index):
    queries = load_queries()
    assert len(queries) == 16
    hy = evaluate_retrieval(index, queries, mode="hybrid", k=5)
    bm = evaluate_retrieval(index, queries, mode="bm25", k=5)
    assert hy["n"] == 16
    assert hy["recall@k"] >= 0.8
    assert hy["recall@k"] >= bm["recall@k"] - 1e-9

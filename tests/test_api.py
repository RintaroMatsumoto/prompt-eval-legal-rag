import pytest
from fastapi.testclient import TestClient

from evallab.api.app import create_app
from evallab.llm import MockLLM


@pytest.fixture()
def client():
    app = create_app(client=MockLLM(), api_key=None, rate_limit_per_minute=240)
    return TestClient(app)


def test_health(client):
    r = client.get("/v1/health")
    assert r.status_code == 200
    body = r.json()
    assert body["status"] == "ok"
    assert body["docs"] == 29
    assert "X-Request-Id" in r.headers


def test_search_ok(client):
    r = client.get("/v1/search", params={"q": "委託先", "law_id": "LAW-INFO"})
    assert r.status_code == 200
    body = r.json()
    assert body["count"] >= 1
    assert body["hits"][0]["doc_id"] == "LAW-INFO:2026:A4"
    assert body["hits"][0]["text"]


def test_search_validation_errors(client):
    r = client.get("/v1/search", params={"q": ""})
    assert r.status_code == 400
    assert r.json()["error"]["code"] == "invalid_request"
    r = client.get("/v1/search", params={"q": "x", "limit": 999})
    assert r.status_code == 400
    r = client.get("/v1/search", params={"q": "x", "mode": "bad"})
    assert r.status_code == 400
    assert "request_id" in r.json()["error"]


def test_ask_ok(client):
    r = client.post("/v1/ask", json={"question": "委託先の確認頻度は？", "law_id": "LAW-INFO"})
    assert r.status_code == 200
    body = r.json()
    assert body["citation_valid"] is True
    assert body["citations"]


def test_ask_requires_api_key_when_configured():
    app = create_app(client=MockLLM(), api_key="secret", rate_limit_per_minute=240)
    c = TestClient(app)
    r = c.post("/v1/ask", json={"question": "委託先の確認頻度は？", "law_id": "LAW-INFO"})
    assert r.status_code == 401
    assert r.json()["error"]["code"] == "unauthorized"
    r = c.post(
        "/v1/ask",
        json={"question": "委託先の確認頻度は？", "law_id": "LAW-INFO"},
        headers={"X-API-Key": "secret"},
    )
    assert r.status_code == 200


def test_impact_ok_and_not_found(client):
    r = client.post("/v1/impact", json={"law_id": "LAW-INFO", "old_version": "2024", "new_version": "2026"})
    assert r.status_code == 200
    body = r.json()
    assert body["changes"]["added"][0]["article_id"] == "A6"
    assert body["checklist"]
    r = client.post("/v1/impact", json={"law_id": "NOPE", "old_version": "2024", "new_version": "2026"})
    assert r.status_code == 404
    assert r.json()["error"]["code"] == "not_found"


def test_rate_limit_returns_429():
    app = create_app(client=MockLLM(), api_key=None, rate_limit_per_minute=2)
    c = TestClient(app)
    for _ in range(2):
        assert c.get("/v1/search", params={"q": "委託先"}).status_code == 200
    r = c.get("/v1/search", params={"q": "委託先"})
    assert r.status_code == 429
    assert r.json()["error"]["code"] == "rate_limited"
    assert "Retry-After" in r.headers
    # health is exempt from rate limiting
    assert c.get("/v1/health").status_code == 200

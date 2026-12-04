import pytest
from fastapi.testclient import TestClient

import api


@pytest.fixture
def client(monkeypatch):
    def fake_answer(question, top_k, request_id):
        if question == "boom":
            raise RuntimeError("LLM down")
        return {"answer": "Revenue was $1 billion [1].", "abstained": False,
                "retrieved_chunks": top_k, "abstain_reason": None, "top_score": 0.8,
                "trace_id": None, "timings": {},
                "citations": [{"chunk_id": "c1", "document_id": "doc"}]}

    monkeypatch.setattr(api, "answer_with_citations", fake_answer)
    return TestClient(api.app)


def test_health(client):
    assert client.get("/health").json() == {"status": "ok"}


def test_ask_returns_answer_and_citations(client):
    body = client.post("/ask", json={"query": "What was revenue?", "top_k": 5}).json()
    assert body["answer"] == "Revenue was $1 billion [1]."
    assert body["citations"][0]["chunk_id"] == "c1"
    assert body["retrieved_chunks"] == 5
    assert body["request_id"]


@pytest.mark.parametrize("payload", [
    {"query": ""},                       # too short
    {"query": "x" * 1001},               # too long
    {"query": "revenue?", "top_k": 0},   # top_k out of range
    {"query": "revenue?", "top_k": 21},
])
def test_ask_validates_input(client, payload):
    assert client.post("/ask", json=payload).status_code == 422


def test_whitespace_query_is_rejected(client):
    response = client.post("/ask", json={"query": "   "})
    assert response.status_code == 400
    assert "X-Request-ID" in response.headers


def test_internal_errors_are_hidden(client):
    response = client.post("/ask", json={"query": "boom"})
    assert response.status_code == 500
    assert "LLM down" not in response.text
    assert "X-Request-ID" in response.headers

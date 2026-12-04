"""The abstention gates in answer_with_citations, with retrieval and the LLM stubbed."""

import pytest

import generation


def make_chunks(top_score, n=3):
    return [{"chunk_id": f"c{i}", "document_id": "doc", "text": f"text {i}",
             "score": top_score, "rerank_score": 1.0} for i in range(1, n + 1)]


@pytest.fixture
def system(monkeypatch):
    """Configure what retrieval returns and what the LLM says, and count LLM calls."""
    state = {"chunks": make_chunks(0.8), "answer": "Revenue was $1 billion [1].", "llm_calls": 0}

    def fake_generate(system_prompt, user_prompt):
        state["llm_calls"] += 1
        return state["answer"]

    monkeypatch.setattr(generation, "retrieve", lambda q, top_k=10: state["chunks"])
    monkeypatch.setattr(generation, "generate_answer", fake_generate)
    return state


def ask():
    return generation.answer_with_citations("What was revenue?", top_k=3)


def test_answers_with_citations(system):
    result = ask()
    assert not result["abstained"]
    assert [c["chunk_id"] for c in result["citations"]] == ["c1"]
    assert result["abstain_reason"] is None


def test_abstains_when_nothing_retrieved(system):
    system["chunks"] = []
    result = ask()
    assert result["abstained"] and result["abstain_reason"] == "no_results"
    assert system["llm_calls"] == 0  # no LLM cost when there is no evidence


def test_abstains_below_min_score(system):
    system["chunks"] = make_chunks(generation.MIN_SCORE - 0.01)
    result = ask()
    assert result["abstained"] and result["abstain_reason"] == "low_score"
    assert system["llm_calls"] == 0


def test_abstains_when_model_refuses(system):
    system["answer"] = "I do not have enough evidence in the indexed documents to answer that."
    result = ask()
    assert result["abstained"] and result["abstain_reason"] == "model_refused"
    assert result["citations"] == []


def test_abstains_when_answer_has_no_valid_citation(system):
    system["answer"] = "Revenue was $1 billion [7]."  # only 3 chunks, so [7] is invalid
    result = ask()
    assert result["abstained"] and result["abstain_reason"] == "no_citations"


def test_abstained_answer_never_leaks_model_text(system):
    system["answer"] = "Revenue was $1 billion."  # uncited claim
    result = ask()
    assert "1 billion" not in result["answer"]

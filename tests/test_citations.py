from generation import extract_citations, normalize_citations


def chunks(n):
    return [{"chunk_id": f"c{i}", "document_id": "doc", "source_uri": "f.html",
             "ticker": "AAPL", "document_type": "10-K", "fiscal_period": "2025"}
            for i in range(1, n + 1)]


def cited_ids(answer, n=5):
    return [c["chunk_id"] for c in extract_citations(answer, chunks(n))]


def test_plain_brackets():
    assert cited_ids("Revenue was $416.2 billion [1] and grew [3].") == ["c1", "c3"]


def test_fullwidth_brackets_from_gpt_oss():
    # Some models (e.g. gpt-oss, the earlier LLM) emit 【1】 or 【2†L3-L5】 instead of [1]
    assert cited_ids("Revenue grew 【2】 and margins fell 【4†L1-L3】.") == ["c2", "c4"]


def test_comma_separated_group():
    assert cited_ids("Both companies grew [1, 3].") == ["c1", "c3"]


def test_out_of_range_and_duplicates_are_ignored():
    assert cited_ids("Claim [2]. Same source [2]. Invalid [9]. Zero [0].", n=3) == ["c2"]


def test_no_citations():
    assert cited_ids("Revenue grew strongly.") == []


def test_citation_keeps_metadata():
    [c] = extract_citations("Fact [1].", chunks(1))
    assert c == {"chunk_id": "c1", "document_id": "doc", "source_uri": "f.html",
                 "ticker": "AAPL", "document_type": "10-K", "fiscal_period": "2025"}


def test_normalize_citations():
    assert normalize_citations("A 【1】 and B [2, 3].") == "A [1] and B [2][3]."


import pytest

from app.retrieval import hybrid


def make_result(source, chunk_index, score):
    return {
        "source": source,
        "chunk_index": chunk_index,
        "section": "Test section",
        "content": f"Content for chunk {chunk_index}",
        "score": score,
    }


def test_hybrid_search_combines_and_ranks_results(monkeypatch):
    semantic = [
        make_result("doc.txt", 1, 0.90),
        make_result("doc.txt", 2, 0.80),
    ]

    keyword = [
        make_result("doc.txt", 2, 0.05),
        make_result("doc.txt", 3, 0.04),
    ]

    monkeypatch.setattr(
        hybrid,
        "search_chunks",
        lambda connection, vector, k: semantic,
    )
    monkeypatch.setattr(
        hybrid,
        "search_chunks_keyword",
        lambda connection, query, k: keyword,
    )

    results = hybrid.search_chunks_hybrid(
        connection=None,
        query_vector=[0.1, 0.2],
        query="test query",
        k=3,
        candidate_k=5,
    )

    assert [(r["source"], r["chunk_index"]) for r in results] == [
        ("doc.txt", 2),
        ("doc.txt", 1),
        ("doc.txt", 3),
    ]

    assert results[0]["semantic_rank"] == 2
    assert results[0]["keyword_rank"] == 1
    assert results[1]["semantic_rank"] == 1
    assert results[1]["keyword_rank"] is None
    assert results[2]["semantic_rank"] is None
    assert results[2]["keyword_rank"] == 2


def test_hybrid_search_uses_rrf_not_raw_scores(monkeypatch):
    monkeypatch.setattr(
        hybrid,
        "search_chunks",
        lambda *args: [make_result("semantic.txt", 0, 0.99)],
    )
    monkeypatch.setattr(
        hybrid,
        "search_chunks_keyword",
        lambda *args: [make_result("keyword.txt", 0, 0.01)],
    )

    results = hybrid.search_chunks_hybrid(
        None,
        [0.1],
        "query",
        k=2,
        candidate_k=2,
        rrf_constant=60,
    )

    # Both are rank 1, so their RRF scores are equal despite
    # their very different original retrieval scores.
    assert results[0]["score"] == results[1]["score"]
    assert results[0]["score"] == round(1 / 61, 6)


def test_hybrid_search_rejects_invalid_k():
    with pytest.raises(ValueError):
        hybrid.search_chunks_hybrid(None, [], "query", k=0)


def test_hybrid_search_rejects_candidate_k_smaller_than_k():
    with pytest.raises(ValueError):
        hybrid.search_chunks_hybrid(
            None, [], "query", k=5, candidate_k=3
        )


def test_hybrid_search_rejects_negative_rrf_constant():
    with pytest.raises(ValueError):
        hybrid.search_chunks_hybrid(
            None, [], "query", rrf_constant=-1
        )

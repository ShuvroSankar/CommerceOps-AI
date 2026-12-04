
import pytest

from app.retrieval.keyword import search_chunks_keyword


def test_keyword_search_returns_matching_chunks(monkeypatch):
    class FakeResult:
        def fetchall(self):
            return [
                (
                    "policies/shipping_policy.txt",
                    1,
                    "2. Delivery Time",
                    "Delivery outside Dhaka takes 3-5 business days.",
                    0.75,
                )
            ]

    class FakeConnection:
        def execute(self, query, params):
            assert "websearch_to_tsquery" in query
            assert params == {
                "query": "delivery outside Dhaka",
                "k": 5,
            }
            return FakeResult()

    results = search_chunks_keyword(
        FakeConnection(),
        "delivery outside Dhaka",
    )

    assert len(results) == 1
    assert results[0]["source"] == "policies/shipping_policy.txt"
    assert results[0]["chunk_index"] == 1
    assert results[0]["score"] == 0.75


def test_keyword_search_empty_query():
    class FakeConnection:
        def execute(self, *args, **kwargs):
            pytest.fail("Database should not be queried")

    assert search_chunks_keyword(FakeConnection(), "") == []
    assert search_chunks_keyword(FakeConnection(), "   ") == []


def test_keyword_search_rejects_invalid_k():
    with pytest.raises(ValueError):
        search_chunks_keyword(None, "delivery", k=0)

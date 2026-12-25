import pytest

from app.retrieval.search import search_chunks
from app.retrieval.keyword import search_chunks_keyword
from app.retrieval import hybrid


ROLE_VISIBILITY_CASES = [
    ("viewer", ("public",)),
    ("support_agent", ("public", "internal")),
    ("analyst", ("public", "internal")),
    ("admin", ("public", "internal", "restricted")),
]


class FakeResult:
    def fetchall(self):
        return []


class RecordingConnection:
    def __init__(self):
        self.query = None
        self.params = None

    def execute(self, query, params):
        self.query = query
        self.params = params
        return FakeResult()


@pytest.mark.parametrize("role,visibility", ROLE_VISIBILITY_CASES)
def test_semantic_search_enforces_role_visibility(role, visibility):
    connection = RecordingConnection()

    search_chunks(
        connection,
        [0.1, 0.2, 0.3],
        k=5,
        allowed_visibility=visibility,
    )

    if visibility == ("public",):
        assert "d.visibility = ANY(ARRAY['public']::text[])" in connection.query
        assert "allowed_visibility" not in connection.params
    else:
        assert "d.visibility = ANY(%(allowed_visibility)s)" in connection.query
        assert "ARRAY['public']" not in connection.query
        assert connection.params["allowed_visibility"] == list(visibility)

    assert connection.params["k"] == 5


@pytest.mark.parametrize("role,visibility", ROLE_VISIBILITY_CASES)
def test_keyword_search_enforces_role_visibility(role, visibility):
    connection = RecordingConnection()

    search_chunks_keyword(
        connection,
        "delivery policy",
        k=5,
        allowed_visibility=visibility,
    )

    if visibility == ("public",):
        assert "d.visibility = ANY(ARRAY['public']::text[])" in connection.query
        assert "allowed_visibility" not in connection.params
    else:
        assert "d.visibility = ANY(%(allowed_visibility)s)" in connection.query
        assert "ARRAY['public']" not in connection.query
        assert connection.params["allowed_visibility"] == list(visibility)

    assert connection.params["query"] == "delivery policy"
    assert connection.params["k"] == 5


def test_semantic_search_defaults_to_public_only():
    connection = RecordingConnection()

    search_chunks(connection, [0.1, 0.2])

    assert "d.visibility = ANY(ARRAY['public']::text[])" in connection.query
    assert "allowed_visibility" not in connection.params


def test_keyword_search_defaults_to_public_only():
    connection = RecordingConnection()

    search_chunks_keyword(connection, "delivery")

    assert "d.visibility = ANY(ARRAY['public']::text[])" in connection.query
    assert "allowed_visibility" not in connection.params


@pytest.mark.parametrize("role,visibility", ROLE_VISIBILITY_CASES)
def test_hybrid_search_forwards_same_visibility_to_both_retrievers(
    monkeypatch, role, visibility
):
    calls = []

    def fake_semantic(connection, vector, k, **kwargs):
        calls.append(("semantic", kwargs))
        return []

    def fake_keyword(connection, query, k, **kwargs):
        calls.append(("keyword", kwargs))
        return []

    monkeypatch.setattr(hybrid, "search_chunks", fake_semantic)
    monkeypatch.setattr(hybrid, "search_chunks_keyword", fake_keyword)

    hybrid.search_chunks_hybrid(
        connection=None,
        query_vector=[0.1, 0.2],
        query="delivery",
        k=3,
        candidate_k=5,
        allowed_visibility=visibility,
    )

    assert len(calls) == 2
    assert calls[0][0] == "semantic"
    assert calls[1][0] == "keyword"
    if visibility == ("public",):
        assert calls[0][1] == {}
        assert calls[1][1] == {}
    else:
        assert calls[0][1]["allowed_visibility"] == visibility
        assert calls[1][1]["allowed_visibility"] == visibility

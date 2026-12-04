from app.embeddings.embed import content_type_for, group_by_source
from app.embeddings.model import to_vector_literal


def test_vector_literal_format():
    assert to_vector_literal([0.5, -1.0]) == "[0.50000000,-1.00000000]"


def test_group_by_source_orders_chunks():
    chunks = [
        {"source": "a.txt", "chunk_index": 1},
        {"source": "b.txt", "chunk_index": 0},
        {"source": "a.txt", "chunk_index": 0},
    ]

    groups = group_by_source(chunks)

    assert [c["chunk_index"] for c in groups["a.txt"]] == [0, 1]
    assert list(groups) == ["a.txt", "b.txt"]


def test_content_type_for():
    assert content_type_for("policies/x.txt") == "text/plain"
    assert content_type_for("x.PDF") == "application/pdf"
    assert content_type_for("x.bin") == "application/octet-stream"

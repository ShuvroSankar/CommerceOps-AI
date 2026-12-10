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

def test_embedding_backend_defaults_to_sentence_transformers(monkeypatch):
    from app.embeddings import model

    monkeypatch.setattr(model, "EMBEDDING_BACKEND", "sentence-transformers")

    assert model._validate_backend() == "sentence-transformers"


def test_embedding_backend_accepts_onnx(monkeypatch):
    from app.embeddings import model

    monkeypatch.setattr(model, "EMBEDDING_BACKEND", "onnx")

    assert model._validate_backend() == "onnx"


def test_embedding_backend_rejects_unknown_value(monkeypatch):
    import pytest
    from app.embeddings import model

    monkeypatch.setattr(model, "EMBEDDING_BACKEND", "unknown")

    with pytest.raises(ValueError, match="EMBEDDING_BACKEND"):
        model.embed_texts(["test"])


def test_empty_embedding_input_does_not_load_model(monkeypatch):
    from app.embeddings import model

    def fail_if_called(*args, **kwargs):
        raise AssertionError("Model should not load for empty input")

    monkeypatch.setattr(model, "get_model", fail_if_called)
    monkeypatch.setattr(model, "EMBEDDING_BACKEND", "sentence-transformers")

    assert model.embed_texts([]) == []


def test_embedding_dimension_is_validated(monkeypatch):
    import pytest
    from app.embeddings import model

    monkeypatch.setattr(model, "EMBEDDING_BACKEND", "sentence-transformers")
    monkeypatch.setattr(
        model,
        "_embed_sentence_transformers",
        lambda texts, batch_size: [[0.1, 0.2]],
    )

    with pytest.raises(ValueError, match="384-dimensional"):
        model.embed_texts(["test"])

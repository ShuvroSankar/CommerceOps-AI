from pathlib import Path

import pytest

from app.ingestion.loaders import load_document, discover_documents
from app.ingestion.cleaner import clean_text
from app.ingestion.chunker import chunk_text


def test_load_txt(tmp_path: Path):
    file_path = tmp_path / "sample.txt"
    file_path.write_text("Northstar Commerce", encoding="utf-8")

    assert load_document(file_path) == "Northstar Commerce"


def test_discover_documents(tmp_path: Path):
    (tmp_path / "one.txt").write_text("Text")
    (tmp_path / "two.pdf").touch()
    (tmp_path / "image.png").touch()

    documents = discover_documents(tmp_path)

    assert len(documents) == 2


def test_clean_text():
    text = "Shipping   policy.\r\n\r\n\r\nDelivery   takes 3 days."

    cleaned = clean_text(text)

    assert cleaned == "Shipping policy.\n\nDelivery takes 3 days."


def test_chunk_text_respects_size():
    text = " ".join(["commerce"] * 300)

    chunks = chunk_text(text, max_chars=200, overlap_chars=30)

    assert len(chunks) > 1
    assert all(len(chunk) <= 200 for chunk in chunks)


def test_chunk_text_rejects_invalid_overlap():
    with pytest.raises(ValueError):
        chunk_text("Sample text", max_chars=100, overlap_chars=100)

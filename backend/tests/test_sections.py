from app.ingestion.chunker import chunk_text
from app.ingestion.sections import chunk_document, extract_title

SHIPPING = """NORTHSTAR COMMERCE
SHIPPING POLICY
Version: 1.0
Last Updated: December 1, 2026

1. Shipping Coverage
Northstar Commerce currently delivers throughout Bangladesh.

3. Delivery Charges
Inside Dhaka: BDT 70.
Outside Dhaka: BDT 120.
Orders above BDT 3,000 qualify for free standard delivery.
"""

FAQ = """NORTHSTAR COMMERCE
CUSTOMER FAQ
Version: 1.0

Q: How can I track my order?
A: You receive a tracking reference after dispatch.

Q: Do you offer free delivery?
A: Yes. Standard delivery is free for orders above BDT 3,000.
"""

CATALOG = """NORTHSTAR COMMERCE
PRODUCT CATALOG
Version: 1.0

PRODUCT: NS-WH-101
Name: Wireless Headphones
Price: BDT 2,450

PRODUCT: NS-BG-205
Name: Everyday Backpack
Price: BDT 1,850
"""


def test_title_skips_version_lines():
    header = "NORTHSTAR COMMERCE\nSHIPPING POLICY\nVersion: 1.0\nLast Updated: X\n\n"

    assert extract_title(header) == "NORTHSTAR COMMERCE - SHIPPING POLICY"


def test_numbered_sections_become_chunks():
    chunks = chunk_document(SHIPPING)

    assert [c["section"] for c in chunks] == [
        "1. Shipping Coverage",
        "3. Delivery Charges",
    ]
    assert chunks[1]["content"].startswith(
        "NORTHSTAR COMMERCE - SHIPPING POLICY\n3. Delivery Charges"
    )
    assert "BDT 120" in chunks[1]["content"]
    assert "Bangladesh" not in chunks[1]["content"]


def test_faq_one_chunk_per_question_keeps_answer():
    chunks = chunk_document(FAQ)

    assert len(chunks) == 2
    assert chunks[0]["section"] == "Q: How can I track my order?"
    assert "tracking reference" in chunks[0]["content"]


def test_catalog_one_chunk_per_product():
    chunks = chunk_document(CATALOG)

    assert [c["section"] for c in chunks] == [
        "PRODUCT: NS-WH-101",
        "PRODUCT: NS-BG-205",
    ]
    assert "Backpack" not in chunks[0]["content"]


def test_unstructured_text_falls_back_to_paragraph_chunking():
    text = "First paragraph.\n\nSecond paragraph."

    chunks = chunk_document(text, max_chars=900, overlap_chars=0)

    assert [c["content"] for c in chunks] == chunk_text(text, 900, 0)
    assert chunks[0]["section"] is None


def test_oversized_section_is_split_within_limit():
    long_body = " ".join(["delivery"] * 200)
    text = f"POLICY\n\n1. Long Section\n{long_body}\n"

    chunks = chunk_document(text, max_chars=300, overlap_chars=40)

    assert len(chunks) > 1
    assert all(len(c["content"]) <= 300 for c in chunks)
    assert all(c["section"] == "1. Long Section" for c in chunks)
    assert all(c["content"].startswith("POLICY\n") for c in chunks)

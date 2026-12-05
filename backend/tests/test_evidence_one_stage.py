import pytest

from app.rag.evidence_one_stage import (
    EvidenceAssessmentError,
    aggregate_verdict,
    validate_requirements,
)


STOCK_RESULTS = [
    {
        "source": "products/product_catalog.txt",
        "section": "USB-C Charging Adapter",
        "content": (
            "Name: USB-C Charging Adapter\n"
            "Stock Status: Limited Stock"
        ),
    }
]


def requirement(status, quote=None):
    return {
        "requirement": "The USB-C Charging Adapter is completely out of stock",
        "status": status,
        "evidence_quote": quote,
    }


def test_contradicted_requirement_with_exact_quote_is_valid():
    result = validate_requirements(
        {"requirements": [
            requirement("contradicted", "Stock Status: Limited Stock")
        ]},
        STOCK_RESULTS,
    )

    assert result[0]["status"] == "contradicted"
    assert result[0]["evidence_quote"] == "Stock Status: Limited Stock"


def test_contradicted_requirement_without_quote_is_rejected():
    with pytest.raises(EvidenceAssessmentError):
        validate_requirements(
            {"requirements": [requirement("contradicted")]},
            STOCK_RESULTS,
        )


def test_contradicted_requirement_with_fabricated_quote_is_rejected():
    with pytest.raises(EvidenceAssessmentError):
        validate_requirements(
            {"requirements": [
                requirement("contradicted", "Completely out of stock")
            ]},
            STOCK_RESULTS,
        )


def test_supported_and_contradicted_are_both_resolved():
    result = aggregate_verdict([
        {"status": "supported"},
        {"status": "contradicted"},
    ])

    assert result[0] == "sufficient"


def test_contradicted_and_unsupported_produce_partial():
    result = aggregate_verdict([
        {"status": "contradicted"},
        {"status": "unsupported"},
    ])

    assert result[0] == "partial"


def test_all_unsupported_produce_insufficient():
    result = aggregate_verdict([
        {"status": "unsupported"},
        {"status": "unsupported"},
    ])

    assert result[0] == "insufficient"


def test_empty_requirements_produce_insufficient():
    result = aggregate_verdict([])

    assert result[0] == "insufficient"

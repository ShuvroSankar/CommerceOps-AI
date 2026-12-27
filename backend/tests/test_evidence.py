import json

import pytest

from app.rag.evidence import (
    EvidenceAssessmentError,
    REQUIREMENT_EXTRACTION_PROMPT,
    assess_evidence,
    extract_requirements,
    validate_assessments,
)


class FakeProvider:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def generate(
        self,
        system_prompt,
        user_prompt,
        response_format=None,
        json_schema=None,
    ):
        self.calls.append({
            "system_prompt": system_prompt,
            "user_prompt": user_prompt,
            "response_format": response_format,
        })

        if not self.responses:
            raise AssertionError("Unexpected additional model call.")

        return self.responses.pop(0)


SAMPLE_RESULTS = [
    {
        "source": "policies/shipping_policy.txt",
        "section": "2. Delivery Time",
        "chunk_index": 1,
        "content": "Delivery outside Dhaka takes 3-5 business days.",
        "score": 0.7621,
    }
]


def extraction(requirements):
    return json.dumps({"requirements": requirements})


def verification(assessments):
    return json.dumps({"assessments": assessments})


def extracted_requirement(requirement_id, name):
    return {
        "id": requirement_id,
        "requirement": name,
    }


def assessment(requirement_id, status, quote=None):
    return {
        "id": requirement_id,
        "status": status,
        "evidence_quote": quote,
    }


def make_provider(requirements, assessments):
    return FakeProvider([
        extraction(requirements),
        verification(assessments),
    ])

@pytest.mark.parametrize(
    ("question", "expected_requirement"),
    [
        (
            "When does the warranty begin?",
            "The event or date on which the warranty begins",
        ),
        (
            "How long is the warranty?",
            "The duration of the warranty",
        ),
        (
            "Is accidental damage covered?",
            "Whether accidental damage is covered",
        ),
        (
            "Does the warranty begin at purchase?",
            "Whether the warranty begins at purchase",
        ),
    ],
)
def test_requirement_extraction_preserves_question_intent(
    question,
    expected_requirement,
):
    provider = FakeProvider([
        extraction([
            extracted_requirement("R1", expected_requirement),
        ]),
    ])

    result = extract_requirements(question, provider)

    assert result == [
        extracted_requirement("R1", expected_requirement)
    ]
    assert len(provider.calls) == 1
    assert provider.calls[0]["response_format"] == "json"
    assert provider.calls[0]["user_prompt"].find(question) >= 0
    assert provider.calls[0]["system_prompt"] == REQUIREMENT_EXTRACTION_PROMPT


def test_requirement_extraction_parses_json_encoded_requirements_string():
    expected = [
        extracted_requirement("R1", "Delivery duration outside Dhaka"),
    ]
    provider = FakeProvider([
        json.dumps({"requirements": json.dumps(expected)}),
    ])

    result = extract_requirements(
        "How long does delivery take outside Dhaka?",
        provider,
    )

    assert result == expected


def test_requirement_extraction_rejects_invalid_nested_json_without_logging_content(
    caplog,
):
    malformed = "PRIVATE_RESPONSE_SENTINEL"
    provider = FakeProvider([
        json.dumps({"requirements": malformed}),
    ])

    with pytest.raises(
        EvidenceAssessmentError,
        match="Requirement extraction requirements returned invalid JSON",
    ):
        extract_requirements(
            "How long does delivery take outside Dhaka?",
            provider,
        )

    diagnostic = caplog.text
    assert "requirement_extraction_nested_json_invalid" in diagnostic
    assert f"nested_length={len(malformed)}" in diagnostic
    assert "error_pos=0" in diagnostic
    assert "error_line=1" in diagnostic
    assert "error_col=1" in diagnostic
    assert f"error_char_code={ord(malformed[0])}" in diagnostic
    assert malformed not in diagnostic


def test_all_supported_requirements_produce_sufficient_verdict():
    provider = make_provider(
        [
            extracted_requirement("R1", "Delivery duration outside Dhaka"),
        ],
        [
            assessment(
                "R1",
                "supported",
                "Delivery outside Dhaka takes 3-5 business days.",
            ),
        ],
    )

    result = assess_evidence(
        "How long does delivery take outside Dhaka?",
        SAMPLE_RESULTS,
        provider=provider,
    )

    assert result["verdict"] == "sufficient"
    assert len(result["requirements"]) == 1
    assert result["requirements"][0]["status"] == "supported"
    assert len(provider.calls) == 2
    assert all(call["response_format"] == "json" for call in provider.calls)


def test_mixed_supported_and_unsupported_requirements_produce_partial():
    provider = make_provider(
        [
            extracted_requirement("R1", "Delivery duration"),
            extracted_requirement("R2", "Exact arrival date"),
        ],
        [
            assessment(
                "R1",
                "supported",
                "Delivery outside Dhaka takes 3-5 business days.",
            ),
            assessment("R2", "unsupported"),
        ],
    )

    result = assess_evidence(
        "How long does delivery take, and what exact date will it arrive?",
        SAMPLE_RESULTS,
        provider=provider,
    )

    assert result["verdict"] == "partial"
    assert len(result["requirements"]) == 2


def test_all_unsupported_requirements_produce_insufficient():
    provider = make_provider(
        [
            extracted_requirement("R1", "Weather-related delivery duration"),
            extracted_requirement("R2", "Exact arrival date"),
        ],
        [
            assessment("R1", "unsupported"),
            assessment("R2", "unsupported"),
        ],
    )

    result = assess_evidence(
        "How long will delivery take during severe weather?",
        SAMPLE_RESULTS,
        provider=provider,
    )

    assert result["verdict"] == "insufficient"


def test_partial_requirement_produces_partial_verdict():
    provider = make_provider(
        [
            extracted_requirement(
                "R1",
                "Delivery duration during severe weather",
            ),
        ],
        [
            assessment(
                "R1",
                "partial",
                "Delivery outside Dhaka takes 3-5 business days.",
            ),
        ],
    )

    result = assess_evidence(
        "How long will delivery take during severe weather?",
        SAMPLE_RESULTS,
        provider=provider,
    )

    assert result["verdict"] == "partial"


def test_extraction_does_not_receive_reference_context():
    provider = make_provider(
        [
            extracted_requirement("R1", "Delivery duration"),
        ],
        [
            assessment(
                "R1",
                "supported",
                "Delivery outside Dhaka takes 3-5 business days.",
            ),
        ],
    )

    assess_evidence(
        "How long does delivery take?",
        SAMPLE_RESULTS,
        provider=provider,
    )

    extraction_call = provider.calls[0]

    assert "Delivery outside Dhaka takes" not in extraction_call["user_prompt"]
    assert "reference_context" not in extraction_call["user_prompt"]


def test_verification_receives_extracted_requirements_and_context():
    provider = make_provider(
        [
            extracted_requirement("R1", "Delivery duration"),
        ],
        [
            assessment(
                "R1",
                "supported",
                "Delivery outside Dhaka takes 3-5 business days.",
            ),
        ],
    )

    assess_evidence(
        "How long does delivery take?",
        SAMPLE_RESULTS,
        provider=provider,
    )

    verification_call = provider.calls[1]

    assert "Delivery duration" in verification_call["user_prompt"]
    assert "Delivery outside Dhaka takes 3-5 business days." in (
        verification_call["user_prompt"]
    )


def test_empty_results_skip_both_model_calls():
    provider = FakeProvider([])

    result = assess_evidence(
        "How long does delivery take?",
        [],
        provider=provider,
    )

    assert result["verdict"] == "insufficient"
    assert result["requirements"] == []
    assert provider.calls == []


def test_blank_question_is_rejected():
    provider = FakeProvider([])

    with pytest.raises(ValueError):
        assess_evidence("   ", SAMPLE_RESULTS, provider=provider)

    assert provider.calls == []


def test_invalid_extraction_json_is_rejected():
    provider = FakeProvider(["not valid JSON"])

    with pytest.raises(EvidenceAssessmentError):
        assess_evidence(
            "How long does delivery take?",
            SAMPLE_RESULTS,
            provider=provider,
        )


def test_invalid_verification_json_is_rejected():
    provider = FakeProvider([
        extraction([extracted_requirement("R1", "Delivery duration")]),
        "not valid JSON",
    ])

    with pytest.raises(EvidenceAssessmentError):
        assess_evidence(
            "How long does delivery take?",
            SAMPLE_RESULTS,
            provider=provider,
        )


def test_non_object_extraction_response_is_rejected():
    provider = FakeProvider([
        json.dumps(["Delivery duration"]),
    ])

    with pytest.raises(EvidenceAssessmentError):
        assess_evidence(
            "How long does delivery take?",
            SAMPLE_RESULTS,
            provider=provider,
        )


def test_extra_extraction_field_is_rejected():
    provider = FakeProvider([
        json.dumps({
            "requirements": [
                extracted_requirement("R1", "Delivery duration"),
            ],
            "verdict": "sufficient",
        }),
    ])

    with pytest.raises(EvidenceAssessmentError):
        assess_evidence(
            "How long does delivery take?",
            SAMPLE_RESULTS,
            provider=provider,
        )


def test_duplicate_extracted_requirement_ids_are_rejected():
    provider = FakeProvider([
        extraction([
            extracted_requirement("R1", "Delivery duration"),
            extracted_requirement("R1", "Exact arrival date"),
        ]),
    ])

    with pytest.raises(EvidenceAssessmentError):
        assess_evidence(
            "How long does delivery take?",
            SAMPLE_RESULTS,
            provider=provider,
        )


def test_missing_assessment_is_rejected():
    provider = make_provider(
        [
            extracted_requirement("R1", "Delivery duration"),
            extracted_requirement("R2", "Exact arrival date"),
        ],
        [
            assessment(
                "R1",
                "supported",
                "Delivery outside Dhaka takes 3-5 business days.",
            ),
        ],
    )

    with pytest.raises(EvidenceAssessmentError):
        assess_evidence(
            "How long does delivery take?",
            SAMPLE_RESULTS,
            provider=provider,
        )


def test_unexpected_assessment_id_is_rejected():
    provider = make_provider(
        [
            extracted_requirement("R1", "Delivery duration"),
        ],
        [
            assessment(
                "R2",
                "supported",
                "Delivery outside Dhaka takes 3-5 business days.",
            ),
        ],
    )

    with pytest.raises(EvidenceAssessmentError):
        assess_evidence(
            "How long does delivery take?",
            SAMPLE_RESULTS,
            provider=provider,
        )


def test_duplicate_assessment_ids_are_rejected():
    provider = make_provider(
        [
            extracted_requirement("R1", "Delivery duration"),
        ],
        [
            assessment(
                "R1",
                "supported",
                "Delivery outside Dhaka takes 3-5 business days.",
            ),
            assessment("R1", "unsupported"),
        ],
    )

    with pytest.raises(EvidenceAssessmentError):
        assess_evidence(
            "How long does delivery take?",
            SAMPLE_RESULTS,
            provider=provider,
        )


def test_fabricated_evidence_quote_is_rejected():
    provider = make_provider(
        [
            extracted_requirement("R1", "Delivery duration"),
        ],
        [
            assessment(
                "R1",
                "supported",
                "Delivery takes exactly 2 days.",
            ),
        ],
    )

    with pytest.raises(EvidenceAssessmentError):
        assess_evidence(
            "How long does delivery take?",
            SAMPLE_RESULTS,
            provider=provider,
        )


def test_supported_requirement_without_quote_is_rejected():
    provider = make_provider(
        [
            extracted_requirement("R1", "Delivery duration"),
        ],
        [
            assessment("R1", "supported"),
        ],
    )

    with pytest.raises(EvidenceAssessmentError):
        assess_evidence(
            "How long does delivery take?",
            SAMPLE_RESULTS,
            provider=provider,
        )


def test_unsupported_requirement_with_quote_is_rejected():
    provider = make_provider(
        [
            extracted_requirement("R1", "Exact arrival date"),
        ],
        [
            assessment(
                "R1",
                "unsupported",
                "Delivery outside Dhaka takes 3-5 business days.",
            ),
        ],
    )

    with pytest.raises(EvidenceAssessmentError):
        assess_evidence(
            "What exact date will my order arrive?",
            SAMPLE_RESULTS,
            provider=provider,
        )


def test_invalid_status_is_rejected():
    provider = make_provider(
        [
            extracted_requirement("R1", "Delivery duration"),
        ],
        [
            assessment(
                "R1",
                "unknown",
                "Delivery outside Dhaka takes 3-5 business days.",
            ),
        ],
    )

    with pytest.raises(EvidenceAssessmentError):
        assess_evidence(
            "How long does delivery take?",
            SAMPLE_RESULTS,
            provider=provider,
        )



def test_contradicted_requirement_with_exact_quote_is_sufficient():
    results = [
        {
            "source": "products/product_catalog.txt",
            "section": "USB-C Charging Adapter",
            "chunk_index": 1,
            "content": (
                "Name: USB-C Charging Adapter\n"
                "Stock Status: Limited Stock"
            ),
            "score": 0.8,
        }
    ]

    provider = make_provider(
        [
            extracted_requirement(
                "R1",
                "The USB-C Charging Adapter is completely out of stock",
            ),
        ],
        [
            assessment(
                "R1",
                "contradicted",
                "Stock Status: Limited Stock",
            ),
        ],
    )

    result = assess_evidence(
        "Is the USB-C Charging Adapter completely out of stock?",
        results,
        provider=provider,
    )

    assert result["verdict"] == "sufficient"
    assert result["requirements"][0]["status"] == "contradicted"
    assert result["requirements"][0]["evidence_quote"] == (
        "Stock Status: Limited Stock"
    )


def test_contradicted_requirement_without_quote_is_rejected():
    provider = make_provider(
        [
            extracted_requirement("R1", "Product is completely out of stock"),
        ],
        [
            assessment("R1", "contradicted"),
        ],
    )

    with pytest.raises(EvidenceAssessmentError):
        assess_evidence(
            "Is the product completely out of stock?",
            SAMPLE_RESULTS,
            provider=provider,
        )


def test_supported_and_contradicted_requirements_produce_sufficient():
    results = [
        {
            "source": "products/product_catalog.txt",
            "section": "USB-C Charging Adapter",
            "chunk_index": 1,
            "content": (
                "Name: USB-C Charging Adapter\\n"
                "Stock Status: Limited Stock"
            ),
            "score": 0.8,
        },
        *SAMPLE_RESULTS,
    ]

    provider = make_provider(
        [
            extracted_requirement("R1", "Delivery duration"),
            extracted_requirement(
                "R2",
                "USB-C Charging Adapter is completely out of stock",
            ),
        ],
        [
            assessment(
                "R1",
                "supported",
                "Delivery outside Dhaka takes 3-5 business days.",
            ),
            assessment(
                "R2",
                "contradicted",
                "Stock Status: Limited Stock",
            ),
        ],
    )

    result = assess_evidence(
        "How long does delivery take, and is the USB-C Charging Adapter "
        "completely out of stock?",
        results,
        provider=provider,
    )

    assert result["verdict"] == "sufficient"


def test_contradicted_and_unsupported_requirements_produce_partial():
    results = [
        {
            "source": "products/product_catalog.txt",
            "section": "USB-C Charging Adapter",
            "chunk_index": 1,
            "content": (
                "Name: USB-C Charging Adapter\\n"
                "Stock Status: Limited Stock"
            ),
            "score": 0.8,
        }
    ]

    provider = make_provider(
        [
            extracted_requirement(
                "R1",
                "USB-C Charging Adapter is completely out of stock",
            ),
            extracted_requirement("R2", "Exact remaining inventory quantity"),
        ],
        [
            assessment(
                "R1",
                "contradicted",
                "Stock Status: Limited Stock",
            ),
            assessment("R2", "unsupported"),
        ],
    )

    result = assess_evidence(
        "Is the USB-C Charging Adapter completely out of stock, "
        "and how many units remain?",
        results,
        provider=provider,
    )

    assert result["verdict"] == "partial"


def test_temporal_requirement_accepts_explicit_time_evidence():
    requirements = [
        extracted_requirement(
            "R1",
            "The timeframe within which a damaged item must be reported",
        ),
    ]
    results = [
        {
            "content": (
                "Customers should report damaged items within "
                "48 hours of delivery."
            ),
        },
    ]
    response = verification([
        assessment(
            "R1",
            "supported",
            "Customers should report damaged items within 48 hours of delivery.",
        ),
    ])

    validated = validate_assessments(
        json.loads(response),
        requirements,
        results,
    )

    assert validated[0]["status"] == "supported"


def test_temporal_requirement_rejects_process_only_evidence():
    requirements = [
        extracted_requirement(
            "R1",
            "The duration required for replacement approval",
        ),
    ]
    results = [
        {
            "content": (
                "The support team reviews the report before deciding "
                "on a replacement or refund."
            ),
        },
    ]
    response = verification([
        assessment(
            "R1",
            "supported",
            "The support team reviews the report before deciding on a replacement or refund.",
        ),
    ])

    with pytest.raises(EvidenceAssessmentError):
        validate_assessments(
            json.loads(response),
            requirements,
            results,
        )


def test_refund_duration_cannot_support_replacement_approval_duration():
    requirements = [
        extracted_requirement(
            "R1",
            "The duration required for replacement approval",
        ),
    ]
    results = [
        {
            "content": (
                "Approved refunds are initiated within 5-7 business days "
                "after the returned item passes inspection."
            ),
        },
    ]
    response = verification([
        assessment(
            "R1",
            "supported",
            "Approved refunds are initiated within 5-7 business days "
            "after the returned item passes inspection.",
        ),
    ])

    with pytest.raises(EvidenceAssessmentError):
        validate_assessments(
            json.loads(response),
            requirements,
            results,
        )


def test_incompatible_delivery_range_is_contradicted():
    provider = make_provider(
        [
            extracted_requirement(
                "R1",
                "Whether delivery outside Dhaka takes 1-3 business days",
            ),
        ],
        [
            assessment(
                "R1",
                "contradicted",
                "Delivery outside Dhaka takes 3-5 business days.",
            ),
        ],
    )

    result = assess_evidence(
        "Does delivery outside Dhaka take 1-3 business days?",
        SAMPLE_RESULTS,
        provider=provider,
    )

    assert result["verdict"] == "sufficient"
    assert result["requirements"][0]["status"] == "contradicted"
    assert result["requirements"][0]["evidence_quote"] == (
        "Delivery outside Dhaka takes 3-5 business days."
    )
    assert "23. When a requirement asks whether a specific value" in (
        provider.calls[1]["system_prompt"]
    )

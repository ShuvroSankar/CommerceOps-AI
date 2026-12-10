from app.evaluation.evaluate_generalization import audit_selective_evidence
import json
import pytest

from app.rag.evidence import EvidenceAssessmentError
from app.rag.evidence_two_pass_selective import (
    select_relevant_negative_candidates,
    validate_positive_selection,
    classify_positive_coverage,
    build_positive_source_context,
    classify_evidence_relationship,
    validate_evidence_relationship,
    reconcile_selective_evidence,
)


def candidate(candidate_id, content):
    return {
        "id": candidate_id,
        "content": content,
    }


def test_payment_policy_unrelated_exclusion_is_filtered():
    candidates = [
        candidate("C007", "- bKash."),
        candidate("C008", "- Nagad."),
        candidate(
            "C017",
            "The policy does not specify installment plans, "
            "foreign-currency payments, cryptocurrency, "
            "bank-transfer payments, or a separate COD service fee.",
        ),
    ]

    result = select_relevant_negative_candidates(
        "A list of mobile financial services accepted as payment methods.",
        candidates,
        positive_candidate_ids={"C007", "C008"},
    )

    assert result == []


def test_positive_delivery_line_is_excluded_from_negative_candidates():
    candidates = [
        candidate(
            "C006",
            "- Outside Dhaka: 4-6 business days after order confirmation.",
        ),
        candidate(
            "C020",
            "The standard policy does not specify same-day delivery, "
            "express delivery charges, international shipping, "
            "delivery time slots, or compensation for late delivery.",
        ),
    ]

    result = select_relevant_negative_candidates(
        "The standard delivery time outside Dhaka.",
        candidates,
        positive_candidate_ids={"C006"},
    )

    assert result == []


def test_late_delivery_compensation_exclusion_is_retained():
    candidates = [
        candidate(
            "C020",
            "The standard policy does not specify same-day delivery, "
            "express delivery charges, international shipping, "
            "delivery time slots, or compensation for late delivery.",
        ),
    ]

    result = select_relevant_negative_candidates(
        "The compensation provided for late delivery outside Dhaka.",
        candidates,
        positive_candidate_ids=set(),
    )

    assert [item["id"] for item in result] == ["C020"]


def test_positive_promotional_code_line_is_excluded():
    candidates = [
        candidate(
            "C008",
            "- Unless the promotion states otherwise, "
            "only one promotional code may be used per order.",
        ),
    ]

    result = select_relevant_negative_candidates(
        "The number of promotional codes that can normally be used per order.",
        candidates,
        positive_candidate_ids={"C008"},
    )

    assert result == []


def test_referral_reward_exclusion_is_retained():
    candidates = [
        candidate(
            "C015",
            "The policy does not specify a permanent site-wide discount, "
            "a fixed student discount, a referral reward, "
            "or a guaranteed discount for repeat customers.",
        ),
    ]

    result = select_relevant_negative_candidates(
        "The referral reward offered.",
        candidates,
        positive_candidate_ids=set(),
    )

    assert [item["id"] for item in result] == ["C015"]


def test_email_address_is_not_negative_evidence_for_email_requirement():
    candidates = [
        candidate(
            "C007",
            "- Customers can also email support@morrow.example.",
        ),
        candidate(
            "C016",
            "The support policy does not specify a guaranteed response "
            "time, a telephone hotline, live chat availability, "
            "or 24-hour support.",
        ),
    ]

    result = select_relevant_negative_candidates(
        "The email address customers can use to contact support.",
        candidates,
        positive_candidate_ids={"C007"},
    )

    assert result == []


def test_hotline_exclusion_is_retained():
    candidates = [
        candidate(
            "C016",
            "The support policy does not specify a guaranteed response "
            "time, a telephone hotline, live chat availability, "
            "or 24-hour support.",
        ),
    ]

    result = select_relevant_negative_candidates(
        "The telephone hotline number for support.",
        candidates,
        positive_candidate_ids=set(),
    )

    assert [item["id"] for item in result] == ["C016"]


def test_negative_candidate_cannot_cross_requirement_boundary():
    from app.rag.evidence_two_pass_selective import (
        enforce_negative_candidate_eligibility,
    )

    candidates = [
        candidate("C020", "The policy does not specify compensation.")
    ]

    negative = {
        "R1": {
            "classification": "not_specified",
            "candidate_ids": ["C020"],
            "evidence_quotes": ["The policy does not specify compensation."],
        },
        "R2": {
            "classification": "not_specified",
            "candidate_ids": ["C020"],
            "evidence_quotes": ["The policy does not specify compensation."],
        },
    }

    result = enforce_negative_candidate_eligibility(
        negative,
        {
            "R1": set(),
            "R2": {"C020"},
        },
        candidates,
    )

    assert result["R1"]["classification"] == "none"
    assert result["R1"]["candidate_ids"] == []
    assert result["R1"]["evidence_quotes"] == []

    assert result["R2"]["classification"] == "not_specified"
    assert result["R2"]["candidate_ids"] == ["C020"]
    assert result["R2"]["evidence_quotes"] == [
        "The policy does not specify compensation."
    ]


def test_empty_filtered_negative_evidence_becomes_none():
    from app.rag.evidence_two_pass_selective import (
        enforce_negative_candidate_eligibility,
    )

    candidates = [
        candidate("C016", "The policy does not specify a telephone hotline.")
    ]

    negative = {
        "R1": {
            "classification": "not_specified",
            "candidate_ids": ["C016"],
            "evidence_quotes": [
                "The policy does not specify a telephone hotline."
            ],
        }
    }

    result = enforce_negative_candidate_eligibility(
        negative,
        {"R1": set()},
        candidates,
    )

    assert result["R1"]["classification"] == "none"
    assert result["R1"]["candidate_ids"] == []
    assert result["R1"]["evidence_quotes"] == []


def test_positive_context_keeps_complete_matching_source_chunk():
    results = [
        {
            "source": "policies/discount_policy.txt",
            "section": None,
            "content": "PROMOTIONAL CODES:\\n"
            "- Only one promotional code may be used per order.\\n"
            "- Codes must be entered before checkout.",
        },
        {
            "source": "policies/payment_policy.txt",
            "section": None,
            "content": "ACCEPTED PAYMENT METHODS:\\n- bKash.\\n- Nagad.",
        },
    ]

    candidates = [
        {
            "id": "C001",
            "source_index": 1,
            "content": "PROMOTIONAL CODES:",
        },
        {
            "id": "C002",
            "source_index": 1,
            "content": "- Only one promotional code may be used per order.",
        },
        {
            "id": "C003",
            "source_index": 2,
            "content": "- bKash.",
        },
    ]

    result = build_positive_source_context(
        evidence_candidate_ids=["C002"],
        candidates=candidates,
        results=results,
    )

    assert len(result) == 1
    assert result[0]["source"] == "policies/discount_policy.txt"
    assert result[0]["content"] == results[0]["content"]


def test_positive_context_keeps_multiple_selected_source_chunks():
    results = [
        {
            "source": "policies/shipping_policy.txt",
            "section": None,
            "content": "Inside Dhaka: 2-3 business days.",
        },
        {
            "source": "policies/return_refund_policy.txt",
            "section": None,
            "content": "Refunds are initiated within 5-7 business days.",
        },
        {
            "source": "policies/payment_policy.txt",
            "section": None,
            "content": "Accepted methods include bKash and Nagad.",
        },
    ]

    candidates = [
        {"id": "C001", "source_index": 1, "content": "Inside Dhaka: 2-3 business days."},
        {"id": "C002", "source_index": 2, "content": "Refunds are initiated within 5-7 business days."},
        {"id": "C003", "source_index": 3, "content": "Accepted methods include bKash and Nagad."},
    ]

    result = build_positive_source_context(
        evidence_candidate_ids=["C001", "C002"],
        candidates=candidates,
        results=results,
    )

    assert [item["source"] for item in result] == [
        "policies/shipping_policy.txt",
        "policies/return_refund_policy.txt",
    ]


def test_positive_context_is_empty_without_selected_candidates():
    results = [
        {
            "source": "policies/discount_policy.txt",
            "section": None,
            "content": "Only one promotional code may be used per order.",
        },
    ]

    result = build_positive_source_context(
        evidence_candidate_ids=[],
        candidates=[
            {
                "id": "C001",
                "source_index": 1,
                "content": "Only one promotional code may be used per order.",
            }
        ],
        results=results,
    )

    assert result == []

def test_selective_audit_reconstructs_candidates_for_legacy_records():
    records = [
        {
            "id": "LEGACY-001",
            "retrieved_context": [
                {
                    "source": "policies/warranty_policy.txt",
                    "section": "Warranty",
                    "content": (
                        "WARRANTY POLICY\n"
                        "- Warranty: 6 months from delivery.\n"
                        "- Accidental damage is not covered."
                    ),
                }
            ],
            "requirements": [
                {
                    "id": "R001",
                    "positive_candidate_ids": ["C002"],
                    "positive_evidence_quotes": [
                        "- Warranty: 6 months from delivery."
                    ],
                    "negative_candidate_ids": ["C003"],
                    "negative_evidence_quotes": [
                        "- Accidental damage is not covered."
                    ],
                }
            ],
        }
    ]

    audit = audit_selective_evidence(records)

    assert audit["requirements_checked"] == 1
    assert audit["requirements_with_integrity_errors"] == 0
    assert audit["candidate_sources"] == {
        "stored": 0,
        "reconstructed": 1,
    }
    assert audit["total_quotes"] == 2
    assert audit["valid_exact_quotes"] == 2
    assert audit["invalid_quotes"] == 0
    assert audit["quote_validity"] == 1.0

class FakeRelationshipProvider:
    def __init__(self, response):
        self.response = response
        self.calls = []

    def generate(self, **kwargs):
        self.calls.append(kwargs)
        return json.dumps(self.response)


@pytest.mark.parametrize(
    "relationship",
    [
        "contradicts",
        "qualifies",
        "compatible",
        "unrelated",
        "uncertain",
    ],
)
def test_evidence_relationship_accepts_all_allowed_labels(relationship):
    assert validate_evidence_relationship(
        {"relationship": relationship}
    ) == relationship


@pytest.mark.parametrize(
    "response",
    [
        None,
        [],
        {},
        {"relationship": "unknown"},
        {"relationship": "compatible", "reason": "extra field"},
        {"wrong_key": "compatible"},
    ],
)
def test_evidence_relationship_rejects_invalid_responses(response):
    with pytest.raises(EvidenceAssessmentError):
        validate_evidence_relationship(response)


def test_evidence_relationship_normalizes_qualified_to_qualifies():
    assert validate_evidence_relationship(
        {"relationship": "qualified"}
    ) == "qualifies"


def test_g020_timing_restriction_can_be_classified_as_compatible():
    positive = [
        "- A promotional code must be entered at checkout before the order is placed."
    ]
    negative = [
        "- A code cannot be applied after an order has been confirmed."
    ]
    provider = FakeRelationshipProvider(
        {"relationship": "compatible"}
    )

    result = classify_evidence_relationship(
        requirement="A promotional code must be entered before the discount is applied.",
        positive_quotes=positive,
        negative_quotes=negative,
        provider=provider,
    )

    assert result == "compatible"
    assert len(provider.calls) == 1

    payload = json.loads(provider.calls[0]["user_prompt"])
    assert payload["positive_evidence"] == positive
    assert payload["negative_evidence"] == negative


def test_relationship_classifier_rejects_empty_evidence_without_provider_call():
    provider = FakeRelationshipProvider(
        {"relationship": "compatible"}
    )

    with pytest.raises(ValueError):
        classify_evidence_relationship(
            requirement="A promotional code must be entered before the discount is applied.",
            positive_quotes=[],
            negative_quotes=["A code cannot be applied after an order is confirmed."],
            provider=provider,
        )

    assert provider.calls == []

def reconciliation_fixture(
    positive_classification="complete",
    negative_classification="contradicted",
    relationship="compatible",
):
    requirements = [
        {
            "id": "R001",
            "requirement": "A promotional code must be entered before checkout.",
        }
    ]
    positive = {
        "R001": {
            "classification": positive_classification,
            "candidate_ids": ["C001"],
            "evidence_quotes": ["A code must be entered before checkout."],
        }
    }
    negative = {
        "R001": {
            "classification": negative_classification,
            "candidate_ids": ["C002"] if negative_classification != "none" else [],
            "evidence_quotes": (
                ["A code cannot be applied after order confirmation."]
                if negative_classification != "none"
                else []
            ),
        }
    }
    relationships = (
        {"R001": relationship} if relationship is not None else {}
    )
    return requirements, positive, negative, relationships


@pytest.mark.parametrize(
    "relationship, expected",
    [
        ("compatible", "supported"),
        ("unrelated", "supported"),
        ("qualifies", "partial"),
        ("contradicts", "partial"),
        ("uncertain", "partial"),
    ],
)
def test_reconciliation_uses_evidence_relationship(relationship, expected):
    requirements, positive, negative, relationships = reconciliation_fixture(
        relationship=relationship
    )

    result = reconcile_selective_evidence(
        requirements, positive, negative, relationships
    )

    assert result[0]["status"] == expected
    assert result[0]["evidence_relationship"] == relationship


def test_reconciliation_keeps_partial_positive_coverage_partial():
    requirements, positive, negative, relationships = reconciliation_fixture(
        positive_classification="partial",
        relationship="compatible",
    )

    result = reconcile_selective_evidence(
        requirements, positive, negative, relationships
    )

    assert result[0]["status"] == "partial"


def test_reconciliation_preserves_positive_only_behavior():
    requirements, positive, negative, relationships = reconciliation_fixture(
        negative_classification="none",
        relationship=None,
    )

    result = reconcile_selective_evidence(
        requirements, positive, negative, relationships
    )

    assert result[0]["status"] == "supported"
    assert result[0]["evidence_relationship"] is None


def test_reconciliation_preserves_negative_only_behavior():
    requirements, positive, negative, relationships = reconciliation_fixture(
        positive_classification="none",
        negative_classification="contradicted",
        relationship=None,
    )

    result = reconcile_selective_evidence(
        requirements, positive, negative, relationships
    )

    assert result[0]["status"] == "contradicted"



def test_positive_selection_accepts_valid_candidate_ids():
    requirements = [
        {"id": "R001", "requirement": "The warranty period."},
        {"id": "R002", "requirement": "The delivery timeframe."},
    ]
    candidates = [
        candidate("C001", "Warranty: 6 months."),
        candidate("C002", "Delivery: 2-3 business days."),
    ]

    result = validate_positive_selection(
        {
            "assessments": [
                {"id": "R001", "candidate_ids": ["C001"]},
                {"id": "R002", "candidate_ids": ["C002"]},
            ]
        },
        requirements,
        candidates,
    )

    assert result["R001"]["candidate_ids"] == ["C001"]
    assert result["R001"]["evidence_quotes"] == ["Warranty: 6 months."]
    assert result["R002"]["candidate_ids"] == ["C002"]


@pytest.mark.parametrize(
    "response",
    [
        {"assessments": [{"id": "R001", "candidate_ids": ["UNKNOWN"]}]},
        {"assessments": [{"id": "R001", "candidate_ids": ["C001", "C001"]}]},
        {"assessments": [{"id": "R001", "candidate_ids": "C001"}]},
        {"assessments": [{"id": "R001", "candidate_ids": ["C001"]}]},
        {"assessments": [
            {"id": "R001", "candidate_ids": ["C001"]},
            {"id": "R001", "candidate_ids": ["C001"]},
        ]},
    ],
)
def test_positive_selection_rejects_invalid_responses(response):
    requirements = [
        {"id": "R001", "requirement": "The warranty period."},
        {"id": "R002", "requirement": "The delivery timeframe."},
    ]
    candidates = [
        candidate("C001", "Warranty: 6 months."),
    ]

    with pytest.raises(EvidenceAssessmentError):
        validate_positive_selection(response, requirements, candidates)


class FakeCoverageProvider:
    def __init__(self, response):
        self.response = response
        self.calls = []

    def generate(self, **kwargs):
        self.calls.append(kwargs)
        return json.dumps(self.response)


def test_positive_coverage_passes_selected_evidence_separately_from_context():
    selected_quotes = [
        "Warranty: 6 months from the delivery date.",
    ]
    source_context = [
        {
            "source": "products/product_catalog.txt",
            "section": "Power Bank",
            "content": (
                "Name: Compact Power Bank\n"
                "Warranty: 6 months from the delivery date."
            ),
        }
    ]
    provider = FakeCoverageProvider({"coverage": "complete"})

    result = classify_positive_coverage(
        question="What is the warranty period for the Compact Power Bank?",
        requirement="The warranty period for the Compact Power Bank.",
        evidence_quotes=selected_quotes,
        source_context=source_context,
        provider=provider,
    )

    assert result == "complete"
    assert len(provider.calls) == 1

    payload = json.loads(provider.calls[0]["user_prompt"])
    assert payload["positive_evidence"] == [
        {"id": "E001", "content": selected_quotes[0]}
    ]
    assert payload["source_context"] == source_context


def test_positive_coverage_returns_none_without_calling_provider():
    provider = FakeCoverageProvider({"coverage": "complete"})

    result = classify_positive_coverage(
        question="What is the warranty period?",
        requirement="The warranty period.",
        evidence_quotes=[],
        source_context=[
            {
                "source": "products/product_catalog.txt",
                "section": None,
                "content": "Warranty: 6 months.",
            }
        ],
        provider=provider,
    )

    assert result == "none"
    assert provider.calls == []


def test_g040_irrelevant_contact_context_cannot_rescue_empty_positive_selection():
    requirements = [
        {
            "id": "R1",
            "requirement": "The telephone hotline number for customer support.",
        }
    ]

    candidates = [
        candidate(
            "C007",
            "- Customers can also email support@morrow.example.",
        ),
        candidate(
            "C018",
            "- The delivery partner may contact the customer "
            "to confirm the delivery address.",
        ),
    ]

    selected = validate_positive_selection(
        {
            "assessments": [
                {"id": "R1", "candidate_ids": []},
            ]
        },
        requirements,
        candidates,
    )

    provider = FakeCoverageProvider({"coverage": "complete"})

    coverage = classify_positive_coverage(
        question="What is the customer-support telephone hotline number?",
        requirement=requirements[0]["requirement"],
        evidence_quotes=selected["R1"]["evidence_quotes"],
        source_context=[
            {
                "source": "customer_faq.txt",
                "section": "Contact",
                "content": "\n".join(
                    item["content"] for item in candidates
                ),
            }
        ],
        provider=provider,
    )

    assert coverage == "none"
    assert provider.calls == []

    positive = {
        "R1": {
            "classification": coverage,
            "candidate_ids": selected["R1"]["candidate_ids"],
            "evidence_quotes": selected["R1"]["evidence_quotes"],
        }
    }

    negative = {
        "R1": {
            "classification": "none",
            "candidate_ids": [],
            "evidence_quotes": [],
        }
    }

    result = reconcile_selective_evidence(
        requirements,
        positive,
        negative,
        {},
    )

    assert result[0]["status"] == "unsupported"
    assert result[0]["positive_evidence_quotes"] == []


def test_reconciliation_defaults_to_partial_when_relationship_is_missing():
    requirements, positive, negative, relationships = reconciliation_fixture(
        relationship=None,
    )

    result = reconcile_selective_evidence(
        requirements, positive, negative, relationships
    )

    assert result[0]["status"] == "partial"
    assert result[0]["evidence_relationship"] is None

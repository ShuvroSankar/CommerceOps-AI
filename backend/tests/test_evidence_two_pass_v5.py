from app.rag.evidence_two_pass_v5 import (
    build_isolated_positive_evidence,
)


def test_builder_keeps_only_selected_lines_and_metadata():
    candidates = [
        {
            "id": "C001",
            "source": "return_policy.txt",
            "section": "Damaged Items",
            "source_index": 1,
            "line_index": 3,
            "content": "Report damaged items within 48 hours.",
        },
        {
            "id": "C002",
            "source": "return_policy.txt",
            "section": "Damaged Items",
            "source_index": 1,
            "line_index": 4,
            "content": "The support team reviews the report.",
        },
    ]

    result = build_isolated_positive_evidence(
        evidence_candidate_ids=["C001"],
        candidates=candidates,
    )

    assert result == [
        {
            "id": "C001",
            "source": "return_policy.txt",
            "section": "Damaged Items",
            "line_index": 3,
            "content": "Report damaged items within 48 hours.",
        }
    ]


import json

from app.rag.evidence_two_pass_v5 import classify_positive_coverage


class FakeProvider:
    def __init__(self):
        self.calls = []

    def generate(self, **kwargs):
        self.calls.append(kwargs)
        return json.dumps({"coverage": "complete"})


def test_classifier_receives_only_selected_evidence():
    evidence = [
        {
            "id": "C001",
            "source": "return_policy.txt",
            "section": "Damaged Items",
            "line_index": 3,
            "content": "Report damaged items within 48 hours.",
        }
    ]
    provider = FakeProvider()

    result = classify_positive_coverage(
        question="When must damaged items be reported?",
        requirement="The reporting timeframe.",
        evidence_items=evidence,
        provider=provider,
    )

    assert result == "complete"
    payload = json.loads(provider.calls[0]["user_prompt"])
    assert payload["positive_evidence"] == evidence
    assert "source_context" not in payload
    assert "48 hours" in provider.calls[0]["user_prompt"]


def test_empty_evidence_skips_provider():
    provider = FakeProvider()

    result = classify_positive_coverage(
        question="What is the support hotline?",
        requirement="The customer-support hotline number.",
        evidence_items=[],
        provider=provider,
    )

    assert result == "none"
    assert provider.calls == []


from app.rag.evidence_two_pass_v5 import (
    enforce_positive_attribute_match,
    enforce_temporal_positive_coverage,
)


def test_reporting_timeframe_uses_direct_48_hour_evidence():
    requirement = "The timeframe within which a damaged item must be reported"
    positive = {
        "classification": "none",
        "candidate_ids": ["C018"],
        "evidence_quotes": [
            "- Customers should report an item that arrives damaged or incorrect within 48 hours of delivery."
        ],
    }

    result = enforce_temporal_positive_coverage(requirement, positive)

    assert result["classification"] == "complete"
    assert result["candidate_ids"] == ["C018"]


def test_standard_delivery_fees_do_not_support_express_charge():
    requirement = "The express delivery charge"
    positive = {
        "classification": "partial",
        "candidate_ids": ["C011", "C012", "C013"],
        "evidence_quotes": [
            "DELIVERY CHARGES:",
            "- Inside Dhaka: BDT 70 per order.",
            "- Outside Dhaka: BDT 120 per order.",
        ],
    }

    result = enforce_positive_attribute_match(requirement, positive)

    assert result["classification"] == "none"
    assert result["candidate_ids"] == []
    assert result["evidence_quotes"] == []


def test_temporal_filter_keeps_candidate_ids_aligned_with_quotes():
    requirement = "The timeframe within which a damaged item must be reported"
    positive = {
        "classification": "none",
        "candidate_ids": ["C018", "C019"],
        "evidence_quotes": [
            "Customers should report damaged items within 48 hours.",
            "The report should include photographs.",
        ],
    }

    result = enforce_temporal_positive_coverage(requirement, positive)

    assert result["classification"] == "complete"
    assert result["candidate_ids"] == ["C018"]
    assert result["evidence_quotes"] == [
        "Customers should report damaged items within 48 hours."
    ]


def test_explicit_warranty_exclusion_completely_answers_coverage_question():
    from app.rag.evidence_two_pass_v5 import (
        enforce_explicit_exclusion_coverage,
    )

    requirement = (
        "Whether accidental damage is covered by the warranty policy"
    )
    positive = {
        "classification": "none",
        "candidate_ids": ["C019"],
        "evidence_quotes": [
            "- Accidental damage, liquid damage, unauthorized repairs, "
            "and normal cosmetic wear are not covered."
        ],
    }

    result = enforce_explicit_exclusion_coverage(requirement, positive)

    assert result["classification"] == "complete"
    assert result["candidate_ids"] == ["C019"]
    assert result["evidence_quotes"] == positive["evidence_quotes"]


def test_unrelated_not_specified_statement_does_not_answer_coverage_question():
    from app.rag.evidence_two_pass_v5 import (
        enforce_explicit_exclusion_coverage,
    )

    requirement = (
        "Whether accidental damage is covered by the warranty policy"
    )
    positive = {
        "classification": "none",
        "candidate_ids": ["C020"],
        "evidence_quotes": [
            "The policy does not specify a fixed repair completion time."
        ],
    }

    result = enforce_explicit_exclusion_coverage(requirement, positive)

    assert result["classification"] == "none"
    assert result["candidate_ids"] == []
    assert result["evidence_quotes"] == []


def test_unrelated_durations_do_not_support_power_bank_recharge_time():
    requirement = "The time required to fully recharge the Compact Power Bank"
    positive = {
        "classification": "complete",
        "candidate_ids": ["C017", "C024", "C040", "C051"],
        "evidence_quotes": [
            "Battery Life: Up to 8 hours on the lowest brightness setting.",
            "- Outside Dhaka: 4-6 business days after order confirmation.",
            "- Approved refunds are initiated within 5-7 business days after inspection.",
            "Warranty: 12 months from the delivery date.",
        ],
    }

    from app.rag.evidence_two_pass_v5 import enforce_positive_attribute_match

    result = enforce_positive_attribute_match(requirement, positive)

    assert result["classification"] == "none"
    assert result["candidate_ids"] == []
    assert result["evidence_quotes"] == []


def test_direct_recharge_duration_is_accepted():
    requirement = "The time required to fully recharge the Compact Power Bank"
    positive = {
        "classification": "none",
        "candidate_ids": ["C006"],
        "evidence_quotes": [
            "The Compact Power Bank takes approximately 3 hours to fully recharge."
        ],
    }

    from app.rag.evidence_two_pass_v5 import enforce_positive_attribute_match

    result = enforce_positive_attribute_match(requirement, positive)

    assert result["classification"] == "complete"
    assert result["candidate_ids"] == ["C006"]
